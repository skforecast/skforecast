# Unit test predict ForecasterRecursiveMultiSeries
# ==============================================================================
import re
import warnings
import pytest
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.exceptions import NotFittedError
from sklearn.compose import ColumnTransformer
from sklearn.compose import TransformedTargetRegressor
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
from xgboost import XGBRegressor
from catboost import CatBoostRegressor

from copy import deepcopy
from skforecast.exceptions import IgnoredArgumentWarning
from skforecast.exceptions import MissingExogWarning, MissingValuesWarning
from skforecast.preprocessing import RollingFeatures, TimeSeriesDifferentiator
from ....recursive import ForecasterRecursiveMultiSeries

# Fixtures
from .fixtures_forecaster_recursive_multiseries import (
    series_wide_range,
    series_wide_dt,
    series_dict_range,
    series_dict_dt,
    exog_wide_range,
    exog_long_dt,
    exog_pred_wide_range,
    exog_pred_long_dt,
    series_dict_nans_train,
    exog_dict_nans_train,
    exog_dict_nans_test,
    series_dict_unordered,
    exog_dict_unordered,
    expected_df_to_long_format
)

series_2 = pd.DataFrame(
    {'1': pd.Series(np.arange(start=0, stop=50)), 
     '2': pd.Series(np.arange(start=50, stop=100))}
).to_dict(orient='series')


@pytest.mark.parametrize(
    "forecaster_kwargs",
    [
        {"estimator": LinearRegression(), "lags": 3},
        {"estimator": LinearRegression(), "lags": 3,
         "window_features": RollingFeatures(stats=['mean'], window_sizes=3)},
        {"estimator": LinearRegression(), "lags": 3,
         "window_features": RollingFeatures(stats=['mean'], window_sizes=3),
         "transformer_series": StandardScaler(), "transformer_exog": StandardScaler()},
        {"estimator": LinearRegression(), "lags": 3,
         "window_features": RollingFeatures(stats=['mean'], window_sizes=3),
         "transformer_series": StandardScaler(), "transformer_exog": StandardScaler(),
         "differentiation": 1},
        {"estimator": LinearRegression(), "lags": 3,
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
    series_local = {k: v.copy() for k, v in series_dict_range.items()}
    exog_local = exog_wide_range[['exog_1']].copy()
    exog_predict_local = exog_pred_wide_range[['exog_1']].copy()
    last_window_local = pd.DataFrame(series_local).iloc[-4:].copy()

    series_copy = {k: v.copy() for k, v in series_local.items()}
    exog_copy = exog_local.copy()
    exog_predict_copy = exog_predict_local.copy()
    last_window_copy = last_window_local.copy()

    forecaster = ForecasterRecursiveMultiSeries(**forecaster_kwargs)
    forecaster.fit(series=series_local, exog=exog_local)
    _ = forecaster.predict(steps=5, exog=exog_predict_local, last_window=last_window_local)

    for k in series_local:
        pd.testing.assert_series_equal(series_local[k], series_copy[k])
    pd.testing.assert_frame_equal(exog_local, exog_copy)
    pd.testing.assert_frame_equal(exog_predict_local, exog_predict_copy)
    pd.testing.assert_frame_equal(last_window_local, last_window_copy)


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
    series_local = {
        'l1': pd.Series(np.arange(20, dtype=float), name='l1'),
        'l2': pd.Series(np.arange(20, 40, dtype=float), name='l2')
    }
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

    forecaster = ForecasterRecursiveMultiSeries(
                     estimator            = LinearRegression(),
                     lags                 = 3,
                     transformer_exog     = transformer_exog,
                     categorical_features = categorical_features
                 )
    forecaster.fit(series=series_local, exog=exog_local)
    _ = forecaster.predict(steps=2, exog=exog_predict_local)

    pd.testing.assert_frame_equal(exog_local, exog_copy)
    pd.testing.assert_frame_equal(exog_predict_local, exog_predict_copy)


def test_predict_NotFittedError_when_fitted_is_False():
    """
    Test NotFittedError is raised when fitted is False.
    """
    forecaster = ForecasterRecursiveMultiSeries(LinearRegression(), lags=5)

    err_msg = re.escape(
        "This Forecaster instance is not fitted yet. Call `fit` with "
        "appropriate arguments before using predict."
    )
    with pytest.raises(NotFittedError, match = err_msg):
        forecaster.predict(steps=5)


def test_predict_ValueError_when_last_window_has_infinite_values_and_transformer_series():
    """
    Test ValueError is raised by the StandardScaler of `transformer_series` when
    `last_window` has infinite values in one series (`transform_numpy` leaves
    them to scikit-learn).
    """
    forecaster = ForecasterRecursiveMultiSeries(
                     estimator          = LinearRegression(),
                     lags               = 5,
                     transformer_series = StandardScaler()
                 )
    forecaster.fit(series=series_2)
    last_window = pd.DataFrame(
        {'1': [45., 46., 47., 48., 49.],
         '2': [95., -np.inf, 97., 98., 99.]},
        index = pd.RangeIndex(start=45, stop=50)
    )

    err_msg = re.escape(
        "Input X contains infinity or a value too large for dtype('float64')."
    )
    with pytest.raises(ValueError, match = err_msg):
        forecaster.predict(steps=3, last_window=last_window)


def test_predict_IgnoredArgumentWarning_when_not_available_self_last_window_for_some_levels():
    """
    Test IgnoredArgumentWarning is raised when last_window is not available for 
    levels because it was not stored during fit.
    """
    forecaster = ForecasterRecursiveMultiSeries(LinearRegression(), lags=5)
    forecaster.fit(series=series_2, store_last_window=['1'])

    warn_msg = re.escape(
        "Levels {'2'} are excluded from prediction "
        "since they were not stored in `last_window_` attribute "
        "during training. If you don't want to retrain the "
        "Forecaster, provide `last_window` as argument."
    )
    with pytest.warns(IgnoredArgumentWarning, match = warn_msg):
        predictions = forecaster.predict(steps=5, levels=['1', '2'], last_window=None)

    expected = pd.DataFrame(
                   data    = np.array([50., 51., 52., 53., 54.]),
                   index   = pd.RangeIndex(start=50, stop=55, step=1),
                   columns = ['1']
               )

    expected = expected_df_to_long_format(expected)

    pd.testing.assert_frame_equal(predictions, expected)


@pytest.mark.parametrize("store_last_window",
                         [['1'], False],
                         ids=lambda slw: f"store_last_window: {slw}")
def test_predict_ValueError_when_not_available_self_last_window_for_levels(store_last_window):
    """
    Test ValueError is raised when last_window is not available for all 
    levels because it was not stored during fit.
    """
    forecaster = ForecasterRecursiveMultiSeries(LinearRegression(), lags=5)
    forecaster.fit(series=series_2, store_last_window=store_last_window)

    err_msg = re.escape(
        "No series to predict. None of the series {'2'} are present in "
        "`last_window_` attribute. Provide `last_window` as argument "
        "in predict method."
    )
    with pytest.raises(ValueError, match = err_msg):
        forecaster.predict(steps=5, levels=['2'], last_window=None)


@pytest.mark.parametrize("method",
                         ['predict', 'create_predict_X'],
                         ids=lambda method: f"method: {method}")
def test_predict_ValueError_when_levels_is_empty_list_with_last_window_and_exog_wide(method):
    """
    Test ValueError is raised when `levels` is an empty list, `last_window`
    is given and `exog` is a wide DataFrame, instead of returning an empty
    DataFrame. The values of a wide `exog` are repeated for each level only
    when there are levels, without them the error is raised by `pd.concat`.
    """
    forecaster = ForecasterRecursiveMultiSeries(LinearRegression(), lags=5)
    forecaster.fit(series=series_dict_range, exog=exog_wide_range[['exog_1']])
    last_window = pd.DataFrame(series_dict_range).iloc[-5:]

    with pytest.raises(ValueError, match="No objects to concatenate"):
        getattr(forecaster, method)(
            steps=5, levels=[], last_window=last_window,
            exog=exog_pred_wide_range[['exog_1']]
        )


def test_predict_IgnoredArgumentWarning_when_levels_is_list_and_different_last_index_in_self_last_window_DatetimeIndex():
    """
    Test IgnoredArgumentWarning is raised when levels is a list and have 
    different last index in last_window attribute using a DatetimeIndex.
    """
    series_3 = {
        '1': series_2['1'].copy(),
        '2': series_2['2'].iloc[:30].copy(),
    }
    series_3['1'].index = pd.date_range(start='2020-01-01', periods=50)
    series_3['2'].index = pd.date_range(start='2020-01-01', periods=30)
    
    exog_2 = {
        '1': exog_wide_range['exog_1'].copy(),
        '2': exog_wide_range['exog_1'].iloc[:30].copy()
    }
    exog_2['1'].index = pd.date_range(start='2020-01-01', periods=50)
    exog_2['2'].index = pd.date_range(start='2020-01-01', periods=30)
    exog_2_pred = {
        '1': exog_pred_wide_range['exog_1'].copy()
    }
    exog_2_pred['1'].index = pd.date_range(start='2020-02-20', periods=50)

    forecaster = ForecasterRecursiveMultiSeries(LinearRegression(), lags=5)
    forecaster.fit(series=series_3, exog=exog_2)

    warn_msg = re.escape(
        "Only series whose last window ends at the same index "
        "can be predicted together. Series that do not reach the "
        "maximum index, '2020-02-19 00:00:00', are excluded "
        "from prediction: {'2'}."
    )
    with pytest.warns(IgnoredArgumentWarning, match = warn_msg):
        predictions = forecaster.predict(steps=5, levels=['1', '2'], last_window=None,
                                         exog = exog_2_pred,)

    expected = pd.DataFrame(
                   data    = np.array([50., 51., 52., 53., 54.]),
                   index   = pd.date_range(start='2020-02-20', periods=5),
                   columns = ['1']
               )

    expected = expected_df_to_long_format(expected)

    pd.testing.assert_frame_equal(predictions, expected)


@pytest.fixture(params=[('1', [50., 51., 52., 53., 54.]), 
                        (['2'], [100., 101., 102., 103., 104.]),
                        (['1', '2'], [[50., 100.],
                                      [51., 101.],
                                      [52., 102.],
                                      [53., 103.],
                                      [54., 104.]])
                        ],
                        ids=lambda d: f'levels: {d[0]}, preds: {d[1]}')
def expected_pandas_dataframe(request):
    """
    This is a pytest fixture. It's a function that can be passed to a
    test so that we have a single block of code that can generate testing
    examples.

    We're using `params` in the call to declare that we want multiple versions
    to be generated. This is similar to the parametrize decorator, but it's difference
    because we can re-use `pd.Series` in multiple tests.
    """
    levels = request.param[0]
    levels_names = [levels] if isinstance(levels, str) else levels
        
    expected_df = pd.DataFrame(
                      data    = request.param[1],
                      columns = levels_names,
                      index   = pd.RangeIndex(start=50, stop=55, step=1)
                  )
    expected_df = expected_df_to_long_format(expected_df)

    return levels, expected_df


def test_predict_output_when_with_fixture(expected_pandas_dataframe):
    """
    Test predict output when using LinearRegression as estimator with pytest fixture.
    This test is equivalent to the next one.
    """
    forecaster = ForecasterRecursiveMultiSeries(LinearRegression(), lags=5)
    forecaster.fit(series=series_2)
    predictions = forecaster.predict(steps=5, levels=expected_pandas_dataframe[0])

    expected = expected_pandas_dataframe[1]

    pd.testing.assert_frame_equal(predictions, expected)


def test_predict_output_when_estimator_is_LinearRegression():
    """
    Test predict output when using LinearRegression as estimator.
    """
    forecaster = ForecasterRecursiveMultiSeries(LinearRegression(), lags=5)
    forecaster.fit(series=series_2)
    predictions_1 = forecaster.predict(steps=5, levels='1')
    expected_1 = pd.DataFrame(
                     data    = np.array([50., 51., 52., 53., 54.]),
                     index   = pd.RangeIndex(start=50, stop=55, step=1),
                     columns = ['1']
                 )

    predictions_2 = forecaster.predict(steps=5, levels=['2'])
    expected_2 = pd.DataFrame(
                     data    = np.array([100., 101., 102., 103., 104.]),
                     index   = pd.RangeIndex(start=50, stop=55, step=1),
                     columns = ['2']
                 )

    predictions_3 = forecaster.predict(steps=5, levels=None)
    expected_3 = pd.DataFrame(
                     data    = np.array([[50., 100.],
                                         [51., 101.],
                                         [52., 102.],
                                         [53., 103.],
                                         [54., 104.]]),
                     index   = pd.RangeIndex(start=50, stop=55, step=1),
                     columns = ['1', '2']
                 )
    
    expected = [expected_1, expected_2, expected_3]
    for i, df in enumerate(expected):
        expected[i] = expected_df_to_long_format(df)

    pd.testing.assert_frame_equal(predictions_1, expected[0])
    pd.testing.assert_frame_equal(predictions_2, expected[1])
    pd.testing.assert_frame_equal(predictions_3, expected[2])


def test_predict_output_when_with_last_window():
    """
    Test predict output when using LinearRegression as estimator and last_window.
    """
    last_window = pd.DataFrame(
                      {'1': [45, 46, 47, 48, 49], 
                       '2': [95, 96, 97, 98, 99], 
                       '3': [1, 2, 3, 4, 5]}, 
                      index = pd.RangeIndex(start=45, stop=50, step=1)
                  )

    forecaster = ForecasterRecursiveMultiSeries(LinearRegression(), lags=5)
    forecaster.fit(series=series_2)
    predictions_1 = forecaster.predict(steps=5, levels='1', last_window=last_window)
    expected_1 = pd.DataFrame(
                     data    = np.array([50., 51., 52., 53., 54.]),
                     index   = pd.RangeIndex(start=50, stop=55, step=1),
                     columns = ['1']
                 )

    predictions_2 = forecaster.predict(steps=5, levels=['2'], last_window=last_window)
    expected_2 = pd.DataFrame(
                     data    = np.array([100., 101., 102., 103., 104.]),
                     index   = pd.RangeIndex(start=50, stop=55, step=1),
                     columns = ['2']
                 )

    predictions_3 = forecaster.predict(steps=5, levels=['1', '2'], last_window=last_window)
    expected_3 = pd.DataFrame(
                     data    = np.array([[50., 100.],
                                         [51., 101.],
                                         [52., 102.],
                                         [53., 103.],
                                         [54., 104.]]),
                     index   = pd.RangeIndex(start=50, stop=55, step=1),
                     columns = ['1', '2']
                 )

    predictions_4 = forecaster.predict(steps=5, levels=None, last_window=last_window[['1', '2']])
    expected_4 = pd.DataFrame(
                     data    = np.array([[50., 100.],
                                         [51., 101.],
                                         [52., 102.],
                                         [53., 103.],
                                         [54., 104.]]),
                     index   = pd.RangeIndex(start=50, stop=55, step=1),
                     columns = ['1', '2']
                 )
    
    expected = [expected_1, expected_2, expected_3, expected_4]
    for i, df in enumerate(expected):
        expected[i] = expected_df_to_long_format(df)

    pd.testing.assert_frame_equal(predictions_1, expected[0])
    pd.testing.assert_frame_equal(predictions_2, expected[1])
    pd.testing.assert_frame_equal(predictions_3, expected[2])
    pd.testing.assert_frame_equal(predictions_4, expected[3])


def test_predict_output_when_with_transform_series():
    """
    Test predict output when using LinearRegression as estimator and StandardScaler.
    """
    forecaster = ForecasterRecursiveMultiSeries(
                     estimator          = LinearRegression(),
                     lags               = 5,
                     transformer_series = StandardScaler()
                 )
    forecaster.fit(series=series_dict_range)
    predictions = forecaster.predict(steps=5, levels='l1')

    expected = pd.DataFrame(
                   data    = np.array([0.52791431, 0.44509712, 0.42176045, 0.48087237, 0.48268008]),
                   index   = pd.RangeIndex(start=50, stop=55, step=1),
                   columns = ['l1']
               )

    expected = expected_df_to_long_format(expected)
    
    pd.testing.assert_frame_equal(predictions, expected)


def test_predict_output_when_with_transform_series_as_dict():
    """
    Test predict output when using LinearRegression as estimator and transformer_series
    is a dict with 2 different transformers.
    """
    transformer_series = {
        'l1': StandardScaler(), 'l2': MinMaxScaler(), '_unknown_level': StandardScaler()
    }
    forecaster = ForecasterRecursiveMultiSeries(
                     estimator          = LinearRegression(),
                     lags               = 5,
                     transformer_series = transformer_series
                 )
    forecaster.fit(series=series_dict_range)
    predictions = forecaster.predict(steps=5, levels=['l1'], suppress_warnings=True)

    expected = pd.DataFrame(
                   data    = np.array([0.59619193, 0.46282914, 0.41738496, 0.48522676, 0.47525733]),
                   index   = pd.RangeIndex(start=50, stop=55, step=1),
                   columns = ['l1']
               )

    expected = expected_df_to_long_format(expected)
    
    pd.testing.assert_frame_equal(predictions, expected)


@pytest.mark.parametrize("transformer_series", 
                         [StandardScaler(),
                          {'l1': StandardScaler(), 'l2': StandardScaler(), '_unknown_level': StandardScaler()}], 
                         ids = lambda tr: f'transformer_series type: {type(tr)}')
def test_predict_output_when_with_transform_series_and_transform_exog(transformer_series):
    """
    Test predict output when using LinearRegression as estimator, StandardScaler
    as transformer_series and transformer_exog as transformer_exog.
    """
    transformer_exog = ColumnTransformer(
                           [('scale', StandardScaler(), ['exog_1']),
                            ('onehot', OneHotEncoder(), ['exog_2'])],
                           remainder = 'passthrough',
                           verbose_feature_names_out = False
                       )
    forecaster = ForecasterRecursiveMultiSeries(
                     estimator          = LinearRegression(),
                     lags               = 5,
                     transformer_series = transformer_series,
                     transformer_exog   = transformer_exog,
                 )
    forecaster.fit(series=series_dict_dt, exog=exog_long_dt)
    predictions = forecaster.predict(steps=5, levels='l1', exog=exog_pred_long_dt)

    expected = pd.DataFrame(
                   data    = np.array([0.53267333, 0.44478046, 0.52579563, 0.57391142, 0.54633594]),
                   index   = pd.date_range(start='2000-02-20', periods=5, freq='D'),
                   columns = ['l1']
               )

    expected = expected_df_to_long_format(expected)
    
    pd.testing.assert_frame_equal(predictions, expected)


@pytest.mark.parametrize("transformer_series", 
                         [StandardScaler(),
                          {'1': StandardScaler(), '2': StandardScaler(), '_unknown_level': StandardScaler()}], 
                         ids = lambda tr: f'transformer_series type: {type(tr)}')
def test_predict_output_when_with_transform_series_and_transform_exog_different_length_series(transformer_series):
    """
    Test predict output when using LinearRegression as estimator, StandardScaler
    as transformer_series and transformer_exog as transformer_exog with series 
    of different lengths.
    """
    series_dict_range_nan = {
        '1': series_dict_range['l1'].copy(),
        '2': series_dict_range['l2'].copy()
    }
    series_dict_range_nan['2'].iloc[:10] = np.nan

    transformer_exog = ColumnTransformer(
                           [('scale', StandardScaler(), ['exog_1']),
                            ('onehot', OneHotEncoder(), ['exog_2'])],
                           remainder = 'passthrough',
                           verbose_feature_names_out = False
                       )
    forecaster = ForecasterRecursiveMultiSeries(
                     estimator          = LinearRegression(),
                     lags               = 5,
                     transformer_series = transformer_series,
                     transformer_exog   = transformer_exog,
                 )
    forecaster.fit(series=series_dict_range_nan, exog=exog_wide_range)
    predictions = forecaster.predict(steps=5, exog=exog_pred_wide_range)

    expected = pd.DataFrame(
                   data    = np.array([[0.52343425, 0.49560898],
                                       [0.42697026, 0.53289813],
                                       [0.48906322, 0.61304224],
                                       [0.55395581, 0.61509108],
                                       [0.52349107, 0.54297301]]),
                   index   = pd.RangeIndex(start=50, stop=55, step=1),
                   columns = ['1', '2']
               )

    expected = expected_df_to_long_format(expected)
    
    pd.testing.assert_frame_equal(predictions, expected)


@pytest.mark.parametrize(
    'categorical_features',
    ['auto', ['exog_2', 'exog_3']],
    ids=lambda cf: f'categorical_features: {cf}'
)
def test_predict_output_when_categorical_features_native_implementation_HistGradientBoostingRegressor(categorical_features):
    """
    Test predict output when using HistGradientBoostingRegressor and categorical variables.
    Native implementation of categorical features in HistGradientBoostingRegressor
    should return the same predictions as the one obtained when using the Forecaster
    to encode the categorical features.
    """
    df_exog = pd.DataFrame(
        {'exog_1': exog_wide_range['exog_1'],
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
    
    # No categorical features managed by the forecaster.
    forecaster = ForecasterRecursiveMultiSeries(
                     estimator          = HistGradientBoostingRegressor(
                                              categorical_features = cat_features,
                                              random_state         = 123
                                          ),
                     lags               = 5,
                     transformer_series = None,
                     transformer_exog   = transformer_exog,
                     categorical_features = None
                 )
    forecaster.fit(series=series_dict_range, exog=df_exog)
    predictions = forecaster.predict(steps=10, exog=exog_predict)

    # Categorical features managed by the forecaster
    forecaster_2 = ForecasterRecursiveMultiSeries(
                       estimator          = HistGradientBoostingRegressor(
                                                random_state = 123
                                            ),
                       lags               = 5,
                       transformer_series = None,
                       transformer_exog   = None,
                       categorical_features = categorical_features
                   )
    forecaster_2.fit(series=series_dict_range, exog=df_exog)
    predictions_2 = forecaster_2.predict(steps=10, exog=exog_predict)

    expected = pd.DataFrame(
                   data = np.array([[0.55674244, 0.54564144],
                                    [0.39860559, 0.53774558],
                                    [0.53719969, 0.63668042],
                                    [0.7759386 , 0.66871809],
                                    [0.56654221, 0.80858451],
                                    [0.43373393, 0.39998025],
                                    [0.49776999, 0.64896715],
                                    [0.47797067, 0.43578494],
                                    [0.49149785, 0.37087107],
                                    [0.68189581, 0.52863857]]),
                   index   = pd.RangeIndex(start=50, stop=60, step=1),
                   columns = ['l1', 'l2']
               )

    expected = expected_df_to_long_format(expected)
    
    pd.testing.assert_frame_equal(predictions, expected)
    pd.testing.assert_frame_equal(predictions_2, expected)


@pytest.mark.parametrize(
    'categorical_features',
    ['auto', ['exog_2', 'exog_3']],
    ids=lambda cf: f'categorical_features: {cf}'
)
def test_predict_output_when_categorical_features_native_implementation_LGBMRegressor(categorical_features):
    """
    Test predict output when using LGBMRegressor and categorical variables.
    Native implementation of categorical features in LGBMRegressor
    should return the same predictions as the one obtained when using the Forecaster
    to encode the categorical features.
    Note: 'auto' is not parametrized here because transformer_exog converts
    string columns to int, so auto cannot detect them as categorical.
    """
    df_exog = pd.DataFrame(
        {'exog_1': exog_wide_range['exog_1'],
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

    forecaster = ForecasterRecursiveMultiSeries(
                     estimator          = LGBMRegressor(random_state=123),
                     lags               = 5,
                     transformer_series = None,
                     transformer_exog   = transformer_exog,
                     fit_kwargs         = {'categorical_feature': cat_features}
                 )
    forecaster.fit(series=series_dict_range, exog=df_exog)
    predictions = forecaster.predict(steps=10, exog=exog_predict)

    forecaster_2 = ForecasterRecursiveMultiSeries(
                       estimator            = LGBMRegressor(random_state=123),
                       lags                 = 5,
                       transformer_series   = None,
                       transformer_exog     = None,
                       categorical_features = categorical_features
                   )
    forecaster_2.fit(series=series_dict_range, exog=df_exog)
    predictions_2 = forecaster_2.predict(steps=10, exog=exog_predict)

    expected = pd.DataFrame(
                   data = np.array([[0.6211422 , 0.73248662],
                                    [0.42283865, 0.45391191],
                                    [0.49351412, 0.661996  ],
                                    [0.71846231, 0.58080355],
                                    [0.55089719, 0.59780378],
                                    [0.39224631, 0.40316854],
                                    [0.46827996, 0.51400857],
                                    [0.67707084, 0.42834292],
                                    [0.45119292, 0.4503941 ],
                                    [0.61998977, 0.65552498]]),
                   index   = pd.RangeIndex(start=50, stop=60, step=1),
                   columns = ['l1', 'l2']
               )

    expected = expected_df_to_long_format(expected)

    pd.testing.assert_frame_equal(predictions, expected)
    pd.testing.assert_frame_equal(predictions_2, expected)


@pytest.mark.parametrize(
    'categorical_features',
    ['auto', ['exog_2', 'exog_3']],
    ids=lambda cf: f'categorical_features: {cf}'
)
def test_predict_output_when_categorical_features_native_implementation_LGBMRegressor_auto(categorical_features):
    """
    Test predict output when using LGBMRegressor and categorical variables with 
    categorical_features='auto'.
    Native implementation of categorical features in LGBMRegressor
    should return the same predictions as the one obtained when using the Forecaster
    to encode the categorical features.
    """
    df_exog = pd.DataFrame(
        {'exog_1': exog_wide_range['exog_1'],
         'exog_2': ['a', 'b', 'c', 'd', 'e'] * 10,
         'exog_3': pd.Categorical(['F', 'G', 'H', 'I', 'J'] * 10)}
    )
    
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
    
    forecaster = ForecasterRecursiveMultiSeries(
                     estimator          = LGBMRegressor(random_state=123),
                     lags               = 5,
                     transformer_series = None,
                     transformer_exog   = transformer_exog,
                     fit_kwargs         = {'categorical_feature': 'auto'}
                 )
    forecaster.fit(series=series_dict_range, exog=df_exog)
    predictions = forecaster.predict(steps=10, exog=exog_predict)

    forecaster_2 = ForecasterRecursiveMultiSeries(
                       estimator            = LGBMRegressor(random_state=123),
                       lags                 = 5,
                       transformer_series   = None,
                       transformer_exog     = None,
                       categorical_features = categorical_features
                   )
    forecaster_2.fit(series=series_dict_range, exog=df_exog)
    predictions_2 = forecaster_2.predict(steps=10, exog=exog_predict)

    expected = pd.DataFrame(
                   data = np.array([[0.6211422 , 0.73248662],
                                    [0.42283865, 0.45391191],
                                    [0.49351412, 0.661996  ],
                                    [0.71846231, 0.58080355],
                                    [0.55089719, 0.59780378],
                                    [0.39224631, 0.40316854],
                                    [0.46827996, 0.51400857],
                                    [0.67707084, 0.42834292],
                                    [0.45119292, 0.4503941 ],
                                    [0.61998977, 0.65552498]]),
                   index   = pd.RangeIndex(start=50, stop=60, step=1),
                   columns = ['l1', 'l2']
               )

    expected = expected_df_to_long_format(expected)
    
    pd.testing.assert_frame_equal(predictions, expected)
    pd.testing.assert_frame_equal(predictions_2, expected)


@pytest.mark.parametrize(
    'encoding',
    ['ordinal', 'ordinal_category'],
    ids=lambda encoding: f'encoding: {encoding}'
)
def test_predict_output_when_categorical_features_and_estimator_is_Pipeline(encoding):
    """
    Test predict output when the estimator is a Pipeline whose last step is
    LGBMRegressor and there are categorical variables. Native categorical
    features are not configured inside a Pipeline, neither the exogenous
    variables nor the series identifier of `encoding='ordinal_category'`, so
    the predictions are the same as the ones obtained when the categorical
    variables are passed already encoded as numeric columns.
    """
    df_exog = pd.DataFrame(
        {'exog_1': exog_wide_range['exog_1'],
         'exog_2': ['a', 'b', 'c', 'd', 'e'] * 10,
         'exog_3': pd.Categorical(['F', 'G', 'H', 'I', 'J'] * 10)}
    )
    df_exog_encoded = pd.DataFrame(
        {'exog_1': exog_wide_range['exog_1'],
         'exog_2': [0., 1., 2., 3., 4.] * 10,
         'exog_3': [0., 1., 2., 3., 4.] * 10}
    )

    exog_predict = df_exog.copy()
    exog_predict.index = pd.RangeIndex(start=50, stop=100)
    exog_predict_encoded = df_exog_encoded.copy()
    exog_predict_encoded.index = pd.RangeIndex(start=50, stop=100)

    forecaster = ForecasterRecursiveMultiSeries(
                     estimator            = make_pipeline(
                                                StandardScaler(),
                                                LGBMRegressor(random_state=123, verbose=-1)
                                            ),
                     lags                 = 5,
                     encoding             = encoding,
                     transformer_series   = None,
                     categorical_features = None
                 )
    forecaster.fit(series=series_dict_range, exog=df_exog_encoded)
    predictions = forecaster.predict(steps=10, exog=exog_predict_encoded)

    forecaster_2 = ForecasterRecursiveMultiSeries(
                       estimator            = make_pipeline(
                                                  StandardScaler(),
                                                  LGBMRegressor(random_state=123, verbose=-1)
                                              ),
                       lags                 = 5,
                       encoding             = encoding,
                       transformer_series   = None,
                       categorical_features = 'auto'
                   )
    forecaster_2.fit(series=series_dict_range, exog=df_exog)
    predictions_2 = forecaster_2.predict(steps=10, exog=exog_predict)

    expected = pd.DataFrame(
                   data = np.array([[0.5414788364, 0.7407089861],
                                    [0.4142828692, 0.3577201885],
                                    [0.5110506645, 0.6972857229],
                                    [0.8320281742, 0.7824326743],
                                    [0.6087446596, 0.5310935523],
                                    [0.3545300306, 0.3285407895],
                                    [0.5098406414, 0.4298397919],
                                    [0.5395456356, 0.3793506078],
                                    [0.4980965072, 0.5260647119],
                                    [0.63759859  , 0.8213540146]]),
                   index   = pd.RangeIndex(start=50, stop=60, step=1),
                   columns = ['l1', 'l2']
               )
    expected = expected_df_to_long_format(expected)

    pd.testing.assert_frame_equal(predictions, expected)
    pd.testing.assert_frame_equal(predictions_2, expected)


def test_predict_output_when_estimator_is_Pipeline_that_keeps_DataFrame_and_ordinal_category():
    """
    Test predict output when `encoding='ordinal_category'` and the estimator is
    a Pipeline whose steps keep the training DataFrame as it is
    (FunctionTransformer without `func`). The forecaster does not configure
    native categorical features inside the Pipeline, but the training matrix
    has `_level_skforecast` with category dtype, so LGBMRegressor still treats
    it as categorical because of its dtype. The predictions are the same as the
    ones of LGBMRegressor without the Pipeline.
    """
    forecaster = ForecasterRecursiveMultiSeries(
                     estimator          = LGBMRegressor(random_state=123, verbose=-1),
                     lags               = 5,
                     encoding           = 'ordinal_category',
                     transformer_series = None
                 )
    forecaster.fit(series=series_dict_range)
    predictions = forecaster.predict(steps=10)

    forecaster_2 = ForecasterRecursiveMultiSeries(
                       estimator          = make_pipeline(
                                                FunctionTransformer(),
                                                LGBMRegressor(random_state=123, verbose=-1)
                                            ),
                       lags               = 5,
                       encoding           = 'ordinal_category',
                       transformer_series = None
                   )
    forecaster_2.fit(series=series_dict_range)
    predictions_2 = forecaster_2.predict(steps=10)

    assert forecaster_2.estimator[-1].booster_.pandas_categorical == [[0, 1]]

    expected = pd.DataFrame(
                   data = np.array([[0.6263723464, 0.6341703498],
                                    [0.5087305258, 0.5726456905],
                                    [0.3863571976, 0.5517213281],
                                    [0.5752463933, 0.5926481307],
                                    [0.6056539549, 0.7855853155],
                                    [0.4890608155, 0.4387804988],
                                    [0.5776834801, 0.4364450897],
                                    [0.5979375666, 0.4050096487],
                                    [0.5376923395, 0.4659759461],
                                    [0.503843297 , 0.6030578693]]),
                   index   = pd.RangeIndex(start=50, stop=60, step=1),
                   columns = ['l1', 'l2']
               )
    expected = expected_df_to_long_format(expected)

    pd.testing.assert_frame_equal(predictions, expected)
    pd.testing.assert_frame_equal(predictions_2, expected)


def test_predict_output_when_window_features():
    """
    Test output of predict when estimator is LGBMRegressor and window features.
    """

    rolling = RollingFeatures(stats=['mean', 'median'], window_sizes=4)
    transformer_exog = ColumnTransformer(
                           [('scale', StandardScaler(), ['exog_1']),
                            ('onehot', OneHotEncoder(), ['exog_2'])],
                           remainder = 'passthrough',
                           verbose_feature_names_out = False
                       )
    
    forecaster = ForecasterRecursiveMultiSeries(
                     estimator          = LGBMRegressor(verbose=-1),
                     lags               = 5,
                     window_features    = rolling,
                     transformer_series = StandardScaler(),
                     transformer_exog   = transformer_exog
                 )
    forecaster.fit(series=series_dict_range, exog=exog_wide_range)
    predictions = forecaster.predict(steps=5, exog=exog_pred_wide_range)

    expected = pd.DataFrame(
                   data = np.array([
                              [0.62360244, 0.72875212],
                              [0.47067417, 0.29193681],
                              [0.56289914, 0.60510683],
                              [0.72004167, 0.74123332],
                              [0.51581126, 0.54273085]]),
                   index   = pd.RangeIndex(start=50, stop=55, step=1),
                   columns = ['l1', 'l2']
               )

    expected = expected_df_to_long_format(expected)
    
    pd.testing.assert_frame_equal(predictions, expected)


def test_predict_output_when_series_and_exog_dict():
    """
    Test output ForecasterRecursiveMultiSeries predict method when series and 
    exog are dictionaries.
    """
    forecaster = ForecasterRecursiveMultiSeries(
                     estimator          = LGBMRegressor(
                         n_estimators=2, random_state=123, verbose=-1, max_depth=2
                     ),
                     lags               = 14,
                     encoding           = 'ordinal',
                     dropna_from_series = False,
                     transformer_series = StandardScaler(),
                     transformer_exog   = StandardScaler()
                 )
    forecaster.fit(
        series=series_dict_nans_train, exog=exog_dict_nans_train, suppress_warnings=True
    )
    predictions = forecaster.predict(
        steps=5, exog=exog_dict_nans_test, suppress_warnings=True
    )
    expected = pd.DataFrame(
        data=np.array(
            [
                [1438.14154717, 2090.79352613, 2166.9832933, 7285.52781428],
                [1438.14154717, 2089.11038884, 2074.55994929, 7488.18398744],
                [1438.14154717, 2089.11038884, 2035.99448247, 7488.18398744],
                [1403.93625654, 2089.11038884, 2035.99448247, 7488.18398744],
                [1403.93625654, 2089.11038884, 2035.99448247, 7488.18398744],
            ]
        ),
        index=pd.date_range(start="2016-08-01", periods=5, freq="D", unit="ns"),
        columns=["id_1000", "id_1001", "id_1003", "id_1004"],
    )

    expected = expected_df_to_long_format(expected)

    pd.testing.assert_frame_equal(predictions, expected)


@pytest.mark.parametrize(
    'rows, columns, expected_values',
    [
        (list(range(100)), ['exog_1', 'exog_2'],
         [[5.106484036157652, -3.648258245197447],
          [8.154359171116097, -7.122723980821137],
          [2.936390945688694, -1.452145008496344],
          [2.7710678131212916, -1.4501338604047387],
          [3.307517264202827, -1.843840645375435]]),
        (list(range(52, 57)), ['exog_1', 'exog_2'],
         [[2.647850416562357, -1.3417549703084646],
          [2.884436633909491, -1.754977200206412],
          [3.307517264202827, -1.843840645375435],
          [3.4529272741470187, -1.8971453241638436],
          [3.4529272741470187, -1.8971453241638436]]),
        ([50, 51, 52], ['exog_1', 'exog_2'],
         [[5.106484036157652, -3.648258245197447],
          [8.154359171116097, -7.122723980821137],
          [2.936390945688694, -1.452145008496344],
          [2.884436633909491, -1.754977200206412],
          [3.4208860849910265, -2.1486839851771093]]),
        ([50, 51, 53, 54, 55], ['exog_1', 'exog_2'],
         [[5.106484036157652, -3.648258245197447],
          [8.154359171116097, -7.122723980821137],
          [3.21079426705582, -1.7914061433153796],
          [2.7710678131212916, -1.4501338604047387],
          [3.307517264202827, -1.843840645375435]]),
        (list(range(50, 55)), ['exog_2'],
         [[2.631339914528938, -1.1628131767455951],
          [2.7710678131212916, -1.4501338604047387],
          [3.307517264202827, -1.843840645375435],
          [3.4529272741470187, -1.8971453241638436],
          [3.4529272741470187, -1.8971453241638436]]),
        ([], ['exog_1', 'exog_2'],
         [[2.647850416562357, -1.3417549703084646],
          [2.884436633909491, -1.754977200206412],
          [3.4208860849910265, -2.1486839851771093],
          [3.535205891784112, -2.147669916993845],
          [3.535205891784112, -2.147669916993845]]),
    ],
    ids=['with_train_period', 'starts_2_steps_late', 'shorter_than_steps',
         'gap', 'missing_column', 'empty']
)
def test_predict_output_when_exog_wide_is_not_aligned_same_as_exog_dict(
    rows, columns, expected_values
):
    """
    Test predict output when a wide `exog` does not follow the dates of the
    steps predicted: it includes the training period, starts late, is shorter
    than steps, has a gap, misses a column or is empty. As with a dict `exog`,
    it is aligned with the predictions by date and column, and missing values
    are filled with NaN (LGBMRegressor handles them natively).
    """
    exog = pd.DataFrame(
        data  = {'exog_1': np.tile(exog_wide_range['exog_1'].to_numpy(), 2),
                 'exog_2': np.arange(100, dtype=float)},
        index = pd.date_range(start='2000-01-01', periods=100, freq='D')
    )
    series = (
        series_wide_dt + exog[['exog_1']].iloc[:50].to_numpy() * np.array([10., -10.])
    )
    exog_pred = exog.iloc[rows][columns]

    forecaster = ForecasterRecursiveMultiSeries(
                     estimator = LGBMRegressor(verbose=-1, random_state=123),
                     lags      = 3
                 )
    forecaster.fit(series=series, exog=exog.iloc[:50])
    predictions_wide = forecaster.predict(
        steps=5, exog=exog_pred, suppress_warnings=True
    )
    predictions_dict = forecaster.predict(
        steps=5, exog={'1': exog_pred, '2': exog_pred}, suppress_warnings=True
    )

    expected = expected_df_to_long_format(
        pd.DataFrame(
            data    = np.array(expected_values),
            index   = pd.date_range(start='2000-02-20', periods=5, freq='D'),
            columns = ['1', '2']
        )
    )

    pd.testing.assert_frame_equal(predictions_wide, expected)
    pd.testing.assert_frame_equal(predictions_dict, expected)


@pytest.mark.parametrize(
    'exog_format', ['wide', 'dict'], ids=lambda fmt: f'exog: {fmt}'
)
@pytest.mark.parametrize(
    'method, kwargs',
    [('predict', {}),
     ('predict_interval', {}),
     ('predict_bootstrapping', {}),
     ('predict_quantiles', {}),
     ('predict_dist', {'distribution': norm}),
     ('create_predict_X', {})],
    ids=['predict', 'predict_interval', 'predict_bootstrapping',
         'predict_quantiles', 'predict_dist', 'create_predict_X']
)
def test_predict_ValueError_when_exog_RangeIndex_starts_before_first_step(
    method, kwargs, exog_format
):
    """
    Test all the prediction methods raise a ValueError when the series have a
    RangeIndex and the index of `exog` (wide or dict) was reset, so it starts
    at 0 instead of at the first step predicted. `exog` is aligned with the
    predictions by the labels of its index: before, the rows labeled 50 to 54
    were used without any warning, which do not exist in a shorter `exog`
    (NaN) and are the values of other steps in a longer one.
    """
    forecaster = ForecasterRecursiveMultiSeries(LinearRegression(), lags=5)
    forecaster.fit(
        series                    = series_dict_range,
        exog                      = exog_wide_range[['exog_1']],
        store_in_sample_residuals = True
    )
    exog_pred = pd.DataFrame(
        data  = {'exog_1': np.arange(100, dtype=float)},
        index = pd.RangeIndex(start=0, stop=100)
    )
    exog_name = "`exog`"
    if exog_format == 'dict':
        exog_pred = {'l1': exog_pred, 'l2': exog_pred}
        exog_name = "`exog` for series 'l1'"

    err_msg = re.escape(
        f"{exog_name} has values before the first step predicted.\n"
        f"    Earliest index of {exog_name} : 0.\n"
        f"    First step predicted : 50.\n"
        f"With a RangeIndex, `exog` is aligned with the predictions by the "
        f"labels of its index, not by position, and they would not match the "
        f"steps predicted if the index was reset.\n"
        f"    - If it includes values previous to the steps predicted, select "
        f"the values from the first step, for example with `.loc[50:]`.\n"
        f"    - If its index was reset, set an index that starts at the first "
        f"step: `pd.RangeIndex(start=50, stop=50 + n)`, where `n` is its "
        f"number of rows."
    )
    with pytest.raises(ValueError, match=err_msg):
        getattr(forecaster, method)(steps=5, exog=exog_pred, **kwargs)


def test_predict_output_when_exog_RangeIndex_and_series_end_at_different_index():
    """
    Test predict when the series have a RangeIndex and end at different
    positions ('l1' at 49 and 'l2' at 39), with an `exog` that starts at 40:
    predicting 'l2' (first step 40) uses its values from 40, and predicting
    'l1' (first step 50) raises a ValueError, since `exog` starts before its
    first step, until `exog` is selected from 50.
    """
    exog = pd.DataFrame(
        data  = {'exog_1': np.tile(exog_wide_range['exog_1'].to_numpy(), 2)},
        index = pd.RangeIndex(start=0, stop=100)
    )
    series = {
        'l1': series_dict_range['l1'],
        'l2': series_dict_range['l2'].iloc[:40]
    }
    exog_pred = exog.iloc[40:]

    forecaster = ForecasterRecursiveMultiSeries(LinearRegression(), lags=5)
    forecaster.fit(series=series, exog=exog.iloc[:50])

    err_msg = re.escape(
        "`exog` has values before the first step predicted.\n"
        "    Earliest index of `exog` : 40.\n"
        "    First step predicted : 50.\n"
    )
    with pytest.raises(ValueError, match=err_msg):
        forecaster.predict(steps=5, levels=['l1'], exog=exog_pred)

    predictions_l2 = forecaster.predict(steps=5, levels=['l2'], exog=exog_pred)
    predictions_l1 = forecaster.predict(
        steps=5, levels=['l1'], exog=exog_pred.loc[50:]
    )

    expected_l2 = expected_df_to_long_format(
        pd.DataFrame(
            data    = np.array([0.5618763921715763, 0.6121198569413201,
                                0.5159279168770733, 0.523102250097231,
                                0.5142220614901246]),
            index   = pd.RangeIndex(start=40, stop=45),
            columns = ['l2']
        )
    )
    expected_l1 = expected_df_to_long_format(
        pd.DataFrame(
            data    = np.array([0.5226611295661129, 0.42588554459415,
                                0.5077919258710316, 0.5472769680410725,
                                0.5220580671038025]),
            index   = pd.RangeIndex(start=50, stop=55),
            columns = ['l1']
        )
    )

    pd.testing.assert_frame_equal(predictions_l2, expected_l2)
    pd.testing.assert_frame_equal(predictions_l1, expected_l1)


@pytest.mark.parametrize("differentiation", 
                         [1, {'1': 1, '2': 1, '_unknown_level': 1}], 
                         ids = lambda diff: f'differentiation: {diff}')
def test_predict_idempotent_when_differentiation(differentiation):
    """
    Test predict returns identical results when called twice consecutively
    with differentiation. Also verifies that self.differentiator_ is not
    modified after predict (no side effects).
    """
    end_train = '2003-01-30 23:59:00'

    series_datetime = series_wide_dt.copy()
    series_datetime.index = pd.date_range(
        start='2003-01-01', periods=len(series_datetime), freq='D'
    )
    series_dict_datetime = {
        "1": series_datetime['1'].loc[:end_train],
        "2": series_datetime['2'].loc[:end_train]
    }

    rng = np.random.default_rng(9876)
    exog = pd.Series(
        rng.normal(loc=0, scale=1, size=len(series_wide_dt)), name='exog'
    )
    exog.index = pd.date_range(start='2003-01-01', periods=len(exog), freq='D')
    exog_dict_datetime = {
        "1": exog.loc[:end_train],
        "2": exog.loc[:end_train]
    }
    exog_pred = {
        '1': exog.loc[end_train:],
        '2': exog.loc[end_train:]
    }

    steps = len(series_datetime.loc[end_train:])

    forecaster = ForecasterRecursiveMultiSeries(
        estimator=LinearRegression(), lags=15, transformer_series=StandardScaler(),
        differentiation=differentiation
    )
    forecaster.fit(series=series_dict_datetime, exog=exog_dict_datetime)

    differentiator_before = deepcopy(forecaster.differentiator_)

    predictions_1 = forecaster.predict(steps=steps, exog=exog_pred)
    predictions_2 = forecaster.predict(steps=steps, exog=exog_pred)

    pd.testing.assert_frame_equal(predictions_1, predictions_2)
    for level in differentiator_before:
        if differentiator_before[level] is not None:
            np.testing.assert_array_equal(
                forecaster.differentiator_[level].initial_values,
                differentiator_before[level].initial_values
            )


@pytest.mark.parametrize("differentiation", 
                         [1, {'1': 1, '2': 1, '_unknown_level': 1}], 
                         ids = lambda diff: f'differentiation: {diff}')
def test_predict_output_when_with_exog_and_differentiation_is_1(differentiation):
    """
    Test predict output when using LinearRegression as estimator and differentiation=1.
    """    
    series = series_wide_dt.copy()
    series.index = pd.RangeIndex(start=0, stop=len(series), step=1)

    end_train = 30
    # Data differentiated
    differentiator = TimeSeriesDifferentiator(order=1)
    series_1_diff = differentiator.fit_transform(series['1'].to_numpy())
    series_2_diff = differentiator.fit_transform(series['2'].to_numpy())
    data_diff = pd.DataFrame(
        {'1': series_1_diff, '2': series_2_diff}
    ).dropna()
    data_diff.index = series.index[1:]

    # Simulated exogenous variable
    rng = np.random.default_rng(9876)
    exog = pd.Series(
        rng.normal(loc=0, scale=1, size=len(series)), index=series.index, name='exog'
    )
    exog_diff = exog.iloc[1:]

    steps = len(data_diff.loc[end_train + 1:])

    series_dict_train_diff = data_diff.loc[:end_train].to_dict(orient='series')
    forecaster_1 = ForecasterRecursiveMultiSeries(
        estimator=LinearRegression(), lags=15, transformer_series=None
    )
    forecaster_1.fit(series=series_dict_train_diff, exog=exog_diff.loc[:end_train])
    predictions_diff = forecaster_1.predict(steps=steps, exog=exog_diff.loc[end_train + 1:])
    # Revert the differentiation
    predictions_diff = pd.pivot_table(
        predictions_diff, index=predictions_diff.index, columns="level", values="pred"
    )
    last_value_train = series.loc[:end_train].iloc[[-1]]
    predictions_1 = pd.concat([last_value_train, predictions_diff]).cumsum()[1:]
    predictions_1 = expected_df_to_long_format(predictions_1)

    series_train_dict = series.loc[:end_train].to_dict(orient='series')
    forecaster_2 = ForecasterRecursiveMultiSeries(
        estimator=LinearRegression(), lags=15, transformer_series=None, differentiation=differentiation, 
    )
    forecaster_2.fit(series=series_train_dict, exog=exog.loc[:end_train])
    predictions_2 = forecaster_2.predict(steps=steps, exog=exog.loc[end_train + 1:])

    pd.testing.assert_frame_equal(predictions_1, predictions_2)


@pytest.mark.parametrize("differentiation", 
                         [1, {'1': 1, '2': 1, '_unknown_level': 1}], 
                         ids = lambda diff: f'differentiation: {diff}')
def test_predict_output_when_with_exog_differentiation_is_1_and_transformer_series(differentiation):
    """
    Test predict output when using LinearRegression as estimator and differentiation=1,
    and transformer_series is StandardScaler.
    """
    end_train = '2003-01-30 23:59:00'

    # Data scaled and differentiated
    series_datetime = series_wide_dt.copy()
    series_datetime.index = pd.date_range(
        start='2003-01-01', periods=len(series_datetime), freq='D'
    )
    series_dict_datetime = {
        "1": series_datetime['1'].loc[:end_train],
        "2": series_datetime['2'].loc[:end_train]
    }

    scaler_dict = {
        "1": StandardScaler(),
        "2": StandardScaler()
    }

    series_dict_diff = {}
    df_last_value_train = pd.DataFrame()
    for k, v in series_dict_datetime.items():

        scaler_dict[k].fit(v.to_numpy().reshape(-1, 1))
        data_scaled = scaler_dict[k].transform(v.copy().to_numpy().reshape(-1, 1))
        data_scaled = pd.Series(data_scaled.ravel(), index=v.index)
        last_value_train = data_scaled.iloc[[-1]]
        df_last_value_train[k] = last_value_train

        data_scaled_diff = TimeSeriesDifferentiator(order=1).fit_transform(data_scaled.to_numpy())
        data_scaled_diff = pd.Series(data_scaled_diff).dropna()
        data_scaled_diff.index = v.index[1:]
        series_dict_diff[k] = data_scaled_diff
    
    # Simulated exogenous variable
    rng = np.random.default_rng(9876)
    exog = pd.Series(
        rng.normal(loc=0, scale=1, size=len(series_wide_dt)), name='exog'
    )
    exog.index = pd.date_range(start='2003-01-01', periods=len(exog), freq='D')
    exog_dict_datetime = {
        "1": exog.loc[:end_train],
        "2": exog.loc[:end_train]
    }
    exog_diff = {
        '1': exog_dict_datetime['1'].iloc[1:],
        '2': exog_dict_datetime['2'].iloc[1:]
    }
    exog_pred = {
        '1': exog.loc[end_train:],
        '2': exog.loc[end_train:]
    }

    steps = len(series_datetime.loc[end_train:])

    forecaster_1 = ForecasterRecursiveMultiSeries(
        estimator=LinearRegression(), lags=15, transformer_series=None
    )
    forecaster_1.fit(series=series_dict_diff, exog=exog_diff)
    predictions_diff = forecaster_1.predict(steps=steps, exog=exog_pred)
    # Revert the differentiation
    predictions_diff = pd.pivot_table(
        predictions_diff, index=predictions_diff.index, columns="level", values="pred"
    )
    predictions_1 = pd.concat([df_last_value_train, predictions_diff]).cumsum()[1:]
    # Revert the scaling
    for k in scaler_dict.keys():
        predictions_1[k] = scaler_dict[k].inverse_transform(predictions_1[k].to_numpy().reshape(-1, 1))
    predictions_1 = expected_df_to_long_format(predictions_1)

    forecaster_2 = ForecasterRecursiveMultiSeries(
        estimator=LinearRegression(), lags=15, transformer_series=StandardScaler(), differentiation=differentiation
    )
    forecaster_2.fit(series=series_dict_datetime, exog=exog_dict_datetime)
    predictions_2 = forecaster_2.predict(steps=steps, exog=exog_pred)

    pd.testing.assert_frame_equal(predictions_1, predictions_2)


@pytest.mark.parametrize("differentiation", 
                         [2, {'1': 2, '2': 2, '_unknown_level': 2}], 
                         ids = lambda diff: f'differentiation: {diff}')
def test_predict_output_when_with_exog_and_differentiation_is_2(differentiation):
    """
    Test predict output when using LinearRegression as estimator and differentiation=2.
    """
    series_dt = series_wide_dt.copy()
    series_dt.index = pd.date_range(start='2003-01-01', periods=len(series_dt), freq='D')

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
        rng.normal(loc=0, scale=1, size=len(series_dt)), index=series_dt.index, name='exog'
    )
    exog_diff_2 = exog.iloc[2:]

    end_train = '2003-01-30 23:59:00'
    steps = len(series_dt.loc[end_train:])

    series_dict_train_diff_2 = df_diff_2.loc[:end_train].to_dict(orient='series')
    forecaster_1 = ForecasterRecursiveMultiSeries(
        estimator=LinearRegression(), lags=15, transformer_series=None
    )
    forecaster_1.fit(series=series_dict_train_diff_2, exog=exog_diff_2.loc[:end_train])
    predictions_diff_2 = forecaster_1.predict(steps=steps, exog=exog_diff_2.loc[end_train:])
    
    # Revert the differentiation
    predictions_diff_2 = pd.pivot_table(
        predictions_diff_2, index=predictions_diff_2.index, columns="level", values="pred"
    )
    last_value_train_diff = df_diff_1.loc[:end_train].iloc[[-1]]
    predictions_diff_1 = pd.concat([last_value_train_diff, predictions_diff_2]).cumsum()[1:]
    last_value_train = series_dt.loc[:end_train].iloc[[-1]]
    predictions_1 = pd.concat([last_value_train, predictions_diff_1]).cumsum()[1:]
    predictions_1 = expected_df_to_long_format(predictions_1)

    series_train_dict = series_dt.loc[:end_train].to_dict(orient='series')
    forecaster_2 = ForecasterRecursiveMultiSeries(
        estimator=LinearRegression(), lags=15, transformer_series=None, differentiation=differentiation
    )
    forecaster_2.fit(series=series_train_dict, exog=exog.loc[:end_train])
    predictions_2 = forecaster_2.predict(steps=steps, exog=exog.loc[end_train:])

    pd.testing.assert_frame_equal(predictions_1, predictions_2)


@pytest.mark.parametrize("levels", 
                         [None, ['id_1000', 'id_1001', 'id_1003', 'id_1004', 'id_1005']], 
                         ids = lambda levels: f'levels: {levels}')
def test_predict_output_when_series_and_exog_dict_encoding_None_unknown_level(levels):
    """
    Test output ForecasterRecursiveMultiSeries predict method when series and 
    exog are dictionaries and encoding is None and unknown level with no exog.
    """
    forecaster = ForecasterRecursiveMultiSeries(
                     estimator          = LGBMRegressor(
                         n_estimators=30, random_state=123, verbose=-1, max_depth=4
                     ),
                     lags               = [1, 7, 14],
                     encoding           = None,
                     dropna_from_series = False,
                     transformer_series = None,
                     transformer_exog   = StandardScaler(),
                     differentiation    = 1
                 )
    forecaster.fit(
        series=series_dict_nans_train, exog=exog_dict_nans_train, suppress_warnings=True
    )

    series_to_predict = ['id_1000', 'id_1001', 'id_1003', 'id_1004', 'id_1005']
    last_window = pd.DataFrame(
        {k: v for k, v in forecaster.last_window_.items() if k in series_to_predict}
    )
    last_window['id_1005'] = last_window['id_1004'] * 0.9
    predictions = forecaster.predict(
        steps=5, levels=levels, last_window=last_window,
        exog=exog_dict_nans_test, suppress_warnings=True
    )

    expected = pd.DataFrame(
        data=np.array([
            [1351.44874045, 3267.13419659, 3843.06135374, 7220.15909652, 5776.91782212],
            [1411.73786344, 3537.21728977, 3823.777024  , 7541.54119992, 6083.61461454],
            [1367.56233886, 3595.37617537, 3861.96220571, 7599.93110962, 6018.65643062],
            [1349.98221742, 3730.36025071, 3900.14738742, 7997.86353537, 6213.61087632],
            [1330.33321825, 3752.7395927 , 3850.39111741, 7923.44398373, 6128.67898851]]),
        index=pd.date_range(start="2016-08-01", periods=5, freq="D", unit="ns"),
        columns=["id_1000", "id_1001", "id_1003", "id_1004", "id_1005"],
    )

    expected = expected_df_to_long_format(expected)

    pd.testing.assert_frame_equal(predictions, expected)


@pytest.mark.parametrize("levels", 
                         [None, ['id_1000', 'id_1001', 'id_1003', 'id_1004', 'id_1005']], 
                         ids = lambda levels: f'levels: {levels}')
def test_predict_output_when_series_and_exog_dict_encoding_None_transformer_series_unknown_level(levels):
    """
    Test output ForecasterRecursiveMultiSeries predict method when series and 
    exog are dictionaries and encoding is None and transformer_series is StandardScaler.
    """
    forecaster = ForecasterRecursiveMultiSeries(
                     estimator          = LGBMRegressor(
                         n_estimators=30, random_state=123, verbose=-1, max_depth=4
                     ),
                     lags               = 14,
                     encoding           = None,
                     dropna_from_series = False,
                     transformer_series = StandardScaler(),
                     transformer_exog   = StandardScaler()
                 )
    forecaster.fit(
        series=series_dict_nans_train, exog=exog_dict_nans_train, suppress_warnings=True
    )

    series_to_predict = ['id_1000', 'id_1001', 'id_1003', 'id_1004', 'id_1005']
    last_window = pd.DataFrame(
        {k: v for k, v in forecaster.last_window_.items() if k in series_to_predict}
    )
    last_window['id_1005'] = last_window['id_1004'] * 0.9
    exog_dict_test_2 = exog_dict_nans_test.copy()
    exog_dict_test_2['id_1005'] = exog_dict_test_2['id_1001']
    predictions = forecaster.predict(
        steps=5, levels=levels, last_window=last_window,
        exog=exog_dict_test_2, suppress_warnings=True
    )
    expected = pd.DataFrame(
        data=np.array([
            [1540.61279683, 3160.95721541, 3121.57888505, 7369.19869868, 7011.48712882],
            [1533.43616081, 3157.30206473, 2976.43108071, 8430.97835738, 8401.89546128],
            [1466.94536267, 3215.9383148 , 2991.20843378, 8565.22794876, 8506.18236246],
            [1427.46483497, 3512.06387649, 2806.20216519, 8343.01317975, 8561.27068389],
            [1411.73980543, 3275.61791117, 1959.1294473 , 8360.01068926, 7633.82955233]]),
        index=pd.date_range(start="2016-08-01", periods=5, freq="D", unit="ns"),
        columns=["id_1000", "id_1001", "id_1003", "id_1004", "id_1005"],
    )

    expected = expected_df_to_long_format(expected)

    pd.testing.assert_frame_equal(predictions, expected)


@pytest.mark.parametrize("levels", 
                         [None, ['id_1000', 'id_1001', 'id_1003', 'id_1004', 'id_1005']], 
                         ids = lambda levels: f'levels: {levels}')
def test_predict_output_when_series_and_exog_dict_unknown_level(levels):
    """
    Test output ForecasterRecursiveMultiSeries predict method when series and 
    exog are dictionaries and unknown level.
    """
    forecaster = ForecasterRecursiveMultiSeries(
                     estimator          = LGBMRegressor(
                         n_estimators=30, random_state=123, verbose=-1, max_depth=4
                     ),
                     lags               = [1, 7, 14],
                     encoding           = 'onehot',
                     dropna_from_series = False,
                     transformer_series = StandardScaler(),
                     transformer_exog   = StandardScaler()
                 )
    forecaster.fit(
        series=series_dict_nans_train, exog=exog_dict_nans_train, suppress_warnings=True
    )

    series_to_predict = ['id_1000', 'id_1001', 'id_1003', 'id_1004', 'id_1005']
    last_window = pd.DataFrame(
        {k: v for k, v in forecaster.last_window_.items() if k in series_to_predict}
    )
    last_window['id_1005'] = last_window['id_1004'] * 0.9
    exog_dict_test_2 = exog_dict_nans_test.copy()
    exog_dict_test_2['id_1005'] = exog_dict_test_2['id_1001']
    predictions = forecaster.predict(
        steps=5, levels=levels, last_window=last_window,
        exog=exog_dict_test_2, suppress_warnings=True
    )
    expected = pd.DataFrame(
        data=np.array([
            [1444.89638131, 2608.52179991, 2594.53128524, 7607.65586239, 5178.02908923],
            [1426.33025646, 2522.90927921, 2240.71166036, 7993.7648681 , 4793.03739895],
            [1419.2856951 , 2451.51448204, 2183.50817345, 8473.84457748, 4721.84643207],
            [1368.78988907, 2477.40763584, 2180.37278483, 8528.07173563, 4559.15070243],
            [1324.15676752, 2566.91100046, 2186.03652396, 8767.76813577, 4966.9971064 ]]),
        index=pd.date_range(start="2016-08-01", periods=5, freq="D", unit="ns"),
        columns=["id_1000", "id_1001", "id_1003", "id_1004", "id_1005"],
    )

    expected = expected_df_to_long_format(expected)

    pd.testing.assert_frame_equal(predictions, expected)


def test_predict_output_when_heterogeneous_differentiation_dict():
    """
    Test predict output when using a heterogeneous differentiation dict
    with different orders per series (e.g. {'1': 1, '2': 2}).
    """
    series_dt = series_wide_dt.copy()
    series_dt.index = pd.date_range(start='2003-01-01', periods=len(series_dt), freq='D')

    end_train = '2003-01-30 23:59:00'

    rng = np.random.default_rng(9876)
    exog = pd.Series(
        rng.normal(loc=0, scale=1, size=len(series_dt)), index=series_dt.index, name='exog'
    )

    steps = len(series_dt.loc[end_train:])
    exog_pred = {
        '1': exog.loc[end_train:],
        '2': exog.loc[end_train:]
    }

    forecaster = ForecasterRecursiveMultiSeries(
        estimator=LinearRegression(), lags=13, transformer_series=StandardScaler(),
        differentiation={'1': 1, '2': 2, '_unknown_level': 1}
    )
    forecaster.fit(
        series={'1': series_dt['1'].loc[:end_train], '2': series_dt['2'].loc[:end_train]},
        exog={'1': exog.loc[:end_train], '2': exog.loc[:end_train]}
    )
    predictions = forecaster.predict(steps=steps, exog=exog_pred)

    expected = pd.DataFrame(
        {'1': np.array([0.78447445, 0.59569516, 0.64503116, 0.65233752, 0.39331827,
                        0.33802006, 0.0810483 , 0.58876596, 0.5122754 , 0.60336901,
                        0.46508737, 0.77330937, 0.43557654, 0.47699955, 0.58122697,
                        0.1701123 , 0.74940213, 0.3215311 , 0.34409577, 0.60226041]),
         '2': np.array([ 0.72326234,  0.44841367,  0.70317161,  0.25551067,  0.50565563,
                         0.05472426, -0.10832966, -0.19273854,  0.23524354, -0.04595948,
                        -0.29164503, -0.07091469, -0.48580218, -0.55117844, -0.67644911,
                        -0.78541613, -0.8371177 , -0.73605311, -1.37071367, -1.25120734])},
        index=pd.date_range(start='2003-01-31', periods=steps, freq='D')
    )
    expected = expected_df_to_long_format(expected)

    pd.testing.assert_frame_equal(predictions, expected)


@pytest.mark.parametrize(
    'estimator, device',
    [(XGBRegressor(n_estimators=5, random_state=123), 'cuda:0'),
     (XGBRegressor(n_estimators=5, random_state=123), 'gpu'),
     (XGBRegressor(n_estimators=5, random_state=123), None),
     (LGBMRegressor(n_estimators=5, verbose=-1, random_state=123), 'cuda')],
    ids=['XGB-cuda:0', 'XGB-gpu', 'XGB-not_set', 'LGBM-cuda']
)
def test_predict_restores_estimator_device(estimator, device):
    """
    Test that predict, which runs on CPU, restores the original device of the
    estimator verbatim, and leaves a device that is not set unset. The device
    is set after fit, so no GPU is needed.
    """
    forecaster = ForecasterRecursiveMultiSeries(estimator, lags=3)
    forecaster.fit(series=series_dict_range)
    if device is not None:
        forecaster.estimator.set_params(device=device)
    forecaster.predict(steps=3)

    assert forecaster.estimator.get_params().get('device') == device


def test_predict_output_when_encoding_onehot_and_series_not_in_alphabetical_order():
    """
    Test predict output when `encoding='onehot'` and the series are not in
    alphabetical order ('c', 'a', 'd', 'b'). The one-hot columns of the
    prediction matrix follow `encoding_mapping_`, as those of the training
    matrix, so each series uses its own column.
    """
    forecaster = ForecasterRecursiveMultiSeries(
                     estimator          = LinearRegression(),
                     lags               = 2,
                     encoding           = 'onehot',
                     transformer_series = None,
                     dropna_from_series = True
                 )
    forecaster.fit(series=series_dict_unordered, suppress_warnings=True)
    predictions = forecaster.predict(steps=2, suppress_warnings=True)

    expected = pd.DataFrame(
        {'level': ['c', 'a', 'd', 'b', 'c', 'a', 'd', 'b'],
         'pred': np.array([6.7285487893, 10.1655085063, 5.6544730032, 6.2489071323,
                           7.8841648026, 11.2932023086, 5.6029193510, 7.2654898680])},
        index=pd.DatetimeIndex(['2020-01-11'] * 4 + ['2020-01-12'] * 4)
    )

    pd.testing.assert_frame_equal(predictions, expected)


@pytest.mark.parametrize(
    "encoding, expected_pred",
    [
        ('ordinal', np.array([7.9141030331, 9.0366090718, 7.8098308274, 8.8198044885,
                              7.5396723503, 9.7230055130, 7.3020742452, 8.9756666102])),
        (None, np.array([9.2055791683, 8.1803752703, 8.9613651365, 8.4324024806,
                         8.4987969814, 8.6561123966, 8.5811338924, 8.6482967876]))
    ],
    ids=['encoding: ordinal', 'encoding: None']
)
def test_predict_output_when_encoding_not_onehot_and_series_not_in_alphabetical_order(
    encoding, expected_pred
):
    """
    Test predict output when `encoding` is 'ordinal' or None and the series are
    not in alphabetical order ('c', 'a', 'd', 'b'). With `levels=None`, the
    levels of each step follow the order of the series, as with 'onehot', not
    the alphabetical order of `encoding_mapping_`.
    """
    forecaster = ForecasterRecursiveMultiSeries(
                     estimator          = LinearRegression(),
                     lags               = 2,
                     encoding           = encoding,
                     transformer_series = None,
                     dropna_from_series = True
                 )
    forecaster.fit(series=series_dict_unordered, suppress_warnings=True)
    predictions = forecaster.predict(steps=2, suppress_warnings=True)

    expected = pd.DataFrame(
        {'level': ['c', 'a', 'd', 'b', 'c', 'a', 'd', 'b'],
         'pred': expected_pred},
        index=pd.DatetimeIndex(['2020-01-11'] * 4 + ['2020-01-12'] * 4)
    )

    assert forecaster.X_train_series_names_in_ == ['c', 'a', 'd', 'b']
    pd.testing.assert_frame_equal(predictions, expected)


def test_predict_output_when_encoding_onehot_and_series_without_rows_in_X_train():
    """
    Test predict output when `encoding='onehot'` and one series ('d') loses
    all its rows in the training matrix (it has no exog and
    `dropna_from_series=True`). The prediction matrix has one column per
    series of `encoding_mapping_`, as the training matrix.
    """
    forecaster = ForecasterRecursiveMultiSeries(
                     estimator          = LinearRegression(),
                     lags               = 2,
                     encoding           = 'onehot',
                     transformer_series = None,
                     dropna_from_series = True
                 )
    forecaster.fit(
        series=series_dict_unordered, exog=exog_dict_unordered, suppress_warnings=True
    )
    index_pred = pd.date_range(start='2020-01-11', periods=2, freq='D')
    exog_pred = {
        'c': pd.DataFrame({'exog_1': [0.5, -0.3]}, index=index_pred),
        'a': pd.DataFrame({'exog_1': [1.2, 0.4]}, index=index_pred),
        'b': pd.DataFrame({'exog_1': [-0.7, 0.9]}, index=index_pred)
    }
    predictions = forecaster.predict(steps=2, exog=exog_pred, suppress_warnings=True)

    expected = pd.DataFrame(
        {'level': ['c', 'a', 'b', 'c', 'a', 'b'],
         'pred': np.array([5.5028033139, 8.9732201648, 6.6545874777,
                           7.1063619350, 12.8568790140, 6.8447158698])},
        index=pd.DatetimeIndex(['2020-01-11'] * 3 + ['2020-01-12'] * 3)
    )

    assert forecaster.X_train_series_names_in_ == ['c', 'a', 'b']
    pd.testing.assert_frame_equal(predictions, expected)


@pytest.mark.parametrize(
    "levels",
    [pd.Index(['1', '2']), np.array(['1', '2'])],
    ids=['pandas_Index', 'numpy_array']
)
def test_predict_output_when_levels_is_pandas_Index_or_numpy_array(levels):
    """
    Test predict output when `levels` is a pandas Index or a numpy array, which
    must give the same predictions as a list.
    """
    series = pd.DataFrame(
        {'1': np.arange(50, dtype=float), '2': np.arange(50, dtype=float) * 2}
    )
    forecaster = ForecasterRecursiveMultiSeries(LinearRegression(), lags=3)
    forecaster.fit(series=series)

    predictions = forecaster.predict(steps=3, levels=levels)
    expected = forecaster.predict(steps=3, levels=['1', '2'])

    assert not expected['pred'].isna().any()
    pd.testing.assert_frame_equal(predictions, expected)


@pytest.mark.parametrize(
    'dtype',
    ['Float64', 'Int64', 'double[pyarrow]'],
    ids=lambda dtype: f'dtype: {dtype}'
)
def test_predict_output_when_series_nullable_dtypes_with_leading_NA(dtype):
    """
    Test predict output when a series has a nullable or pyarrow dtype and
    leading missing values (`pd.NA`) is the same as with float64. Before, `fit`
    raised `TypeError: boolean value of NA is ambiguous`.
    """
    index = pd.date_range(start='2020-01-01', periods=30, freq='D')
    series_float = {
        'a': pd.Series(np.arange(30, dtype=float), index=index),
        'b': pd.Series(np.arange(30, dtype=float) * 2, index=index)
    }
    series_float['a'].iloc[:3] = np.nan
    series_nullable = {k: v.astype(dtype) for k, v in series_float.items()}

    forecaster = ForecasterRecursiveMultiSeries(LinearRegression(), lags=2)
    forecaster.fit(series=series_nullable, suppress_warnings=True)
    predictions = forecaster.predict(steps=2, suppress_warnings=True)

    forecaster_float = ForecasterRecursiveMultiSeries(LinearRegression(), lags=2)
    forecaster_float.fit(series=series_float, suppress_warnings=True)
    expected = forecaster_float.predict(steps=2, suppress_warnings=True)

    pd.testing.assert_frame_equal(predictions, expected)


@pytest.mark.parametrize(
    "exog_format",
    ['wide', 'dict'],
    ids=lambda exog_format: f'exog_format: {exog_format}'
)
@pytest.mark.parametrize(
    "case, warning_category, warning_message",
    [
        ('user_nan', MissingValuesWarning, "has missing values"),
        ('fewer_rows', MissingValuesWarning, "doesn't have as many values as steps"),
        ('dates_gap', MissingValuesWarning, "has no value for some of the 3 steps"),
        ('missing_column', MissingExogWarning, "{'exog_2'} not present in `exog`"),
    ],
    ids=['user_nan', 'fewer_rows', 'dates_gap', 'missing_column']
)
def test_predict_warns_once_when_exog_has_missing_values(
    exog_format, case, warning_category, warning_message
):
    """
    Test predict issues a single warning for each level when the exog used to
    predict has missing values, or they appear when aligning it with the 
    predictions. Before, a wide exog issued a second MissingValuesWarning.
    The exog has an integer column, whose dtype changes with the NaN values.
    The estimator accepts NaN values, so predict does not raise.
    """
    rng = np.random.default_rng(123)
    index = pd.date_range(start='2020-01-01', periods=50, freq='D')
    series = {
        'l1': pd.Series(rng.normal(size=50), index=index),
        'l2': pd.Series(rng.normal(size=50), index=index)
    }
    exog = pd.DataFrame(
        {'exog_1': rng.normal(size=50), 'exog_2': np.arange(50)}, index=index
    )
    forecaster = ForecasterRecursiveMultiSeries(
        HistGradientBoostingRegressor(max_iter=10, random_state=123), lags=3
    )
    forecaster.fit(series=series, exog=exog)

    exog_pred = pd.DataFrame(
        {'exog_1': [1., 2., 3.], 'exog_2': [1, 2, 3]},
        index=pd.date_range(start='2020-02-20', periods=3, freq='D')
    )
    if case == 'user_nan':
        exog_pred['exog_1'] = [1., np.nan, 3.]
    elif case == 'fewer_rows':
        exog_pred = exog_pred.iloc[:2]
    elif case == 'dates_gap':
        exog_pred.index = pd.DatetimeIndex(['2020-02-20', '2020-02-22', '2020-02-23'])
    else:
        exog_pred = exog_pred[['exog_1']]
    if exog_format == 'dict':
        exog_pred = {'l1': exog_pred, 'l2': exog_pred}

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        forecaster.predict(steps=3, exog=exog_pred)

    n_expected_warnings = 1 if exog_format == 'wide' else 2
    warnings_raised = [
        x for x in w
        if issubclass(x.category, (MissingValuesWarning, MissingExogWarning))
    ]
    assert len(warnings_raised) == n_expected_warnings
    for x in warnings_raised:
        assert x.category is warning_category
        assert warning_message in str(x.message)



def test_predict_MissingValuesWarning_when_exog_has_categories_not_seen_in_fit():
    """
    Test predict issues a single MissingValuesWarning when a wide exog has a 
    category not seen during training, which is encoded as NaN. The estimator
    accepts NaN values, so predict does not raise.
    """
    rng = np.random.default_rng(123)
    index = pd.date_range(start='2020-01-01', periods=50, freq='D')
    series = {
        'l1': pd.Series(rng.normal(size=50), index=index),
        'l2': pd.Series(rng.normal(size=50), index=index)
    }
    exog = pd.DataFrame(
        {
            'exog_1': rng.normal(size=50),
            'exog_2': pd.Categorical(rng.choice(['a', 'b'], size=50))
        },
        index=index
    )
    forecaster = ForecasterRecursiveMultiSeries(
        HistGradientBoostingRegressor(max_iter=10, random_state=123), lags=3
    )
    forecaster.fit(series=series, exog=exog)

    exog_pred = pd.DataFrame(
        {'exog_1': [1., 2., 3.], 'exog_2': pd.Categorical(['a', 'c', 'b'])},
        index=pd.date_range(start='2020-02-20', periods=3, freq='D')
    )
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        forecaster.predict(steps=3, exog=exog_pred)

    warnings_raised = [x for x in w if issubclass(x.category, MissingValuesWarning)]
    assert len(warnings_raised) == 1
    assert str(warnings_raised[0].message).startswith(
        "`exog` has missing values after its transformation, for example "
        "categories not seen during training."
    )


@pytest.mark.parametrize(
    "encoding, expected_pred",
    [('ordinal', [0.4868126323074294, 0.5024650068615651, 0.503815764769467,
                  0.5174295272142599, 0.50181482588542, 0.5099601037013929]),
     ('ordinal_category', [0.4868126323074294, 0.5024650068615651, 0.503815764769467,
                           0.5174295272142599, 0.50181482588542, 0.5099601037013929]),
     ('onehot', [0.4868126323074294, 0.502465006861565, 0.503815764769467,
                 0.5174295272142598, 0.50181482588542, 0.5099601037013929]),
     (None, [0.4830736746964662, 0.5061193035744198, 0.5001465472604174,
             0.5212869740377445, 0.4982301921216813, 0.5135969153292497])],
    ids=lambda x: f'{x}'
)
def test_predict_output_when_series_names_are_integers(encoding, expected_pred):
    """
    Test predict output when the series names are integers. The predictions
    are the same as with the names as strings ('l1', 'l2') and the column
    `level` keeps the integers. Before, `fit` raised a `KeyError`.
    """
    series = {
        1: series_dict_dt['l1'].rename(1),
        2: series_dict_dt['l2'].rename(2)
    }
    forecaster = ForecasterRecursiveMultiSeries(
        LinearRegression(), lags=3, encoding=encoding
    )
    forecaster.fit(series=series)
    predictions = forecaster.predict(steps=3)
    predictions_level_2 = forecaster.predict(steps=3, levels=[2])

    index = pd.DatetimeIndex(
        ['2000-02-20', '2000-02-20', '2000-02-21', '2000-02-21',
         '2000-02-22', '2000-02-22']
    )
    expected = pd.DataFrame(
        {'level': [1, 2, 1, 2, 1, 2], 'pred': np.array(expected_pred)},
        index=index
    )

    pd.testing.assert_frame_equal(predictions, expected)
    pd.testing.assert_frame_equal(
        predictions_level_2, expected.loc[expected['level'] == 2]
    )


@pytest.mark.parametrize(
    "method",
    ["predict", "predict_bootstrapping"],
    ids=lambda method: f"method: {method}"
)
def test_predict_ValueError_when_exog_has_NaN_and_estimator_is_linear_model(method):
    """
    Test predict and predict_bootstrapping raise a ValueError naming the
    predictor, the series, the step and the date when `exog` has a missing
    value and the estimator is a linear model, which does not accept them (as
    its `predict` method). Before, the fast path of linear models returned NaN
    predictions from that step on.
    """
    index = pd.date_range(start='2020-01-01', periods=50, freq='D')
    series = {
        'l1': pd.Series(np.arange(50, dtype=float), index=index),
        'l2': pd.Series(np.arange(50, 100, dtype=float), index=index)
    }
    exog = pd.DataFrame({'exog': np.arange(50, dtype=float)}, index=index)
    exog_pred = pd.DataFrame(
        {'exog': [50., 51., 52.]},
        index=pd.date_range(start='2020-02-20', periods=3, freq='D')
    )
    exog_pred_l2 = exog_pred.copy()
    exog_pred_l2.iloc[1, 0] = np.nan
    forecaster = ForecasterRecursiveMultiSeries(
        LinearRegression(), lags=3, encoding='ordinal'
    )
    forecaster.fit(series=series, exog=exog, store_in_sample_residuals=True)

    err_msg = re.escape(
        "Input X contains NaN in the predictors ['exog'] of series ['l2'] at "
        "step 2 (2020-02-21 00:00:00). LinearRegression does not accept missing "
        "values encoded as NaN, so its predictions would be NaN."
    )
    with pytest.raises(ValueError, match=err_msg):
        getattr(forecaster, method)(
            steps             = 3,
            exog              = {'l1': exog_pred, 'l2': exog_pred_l2},
            suppress_warnings = True
        )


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
    estimator with the predictors of `create_predict_X`.
    """
    rng = np.random.default_rng(123)
    index = pd.date_range(start='2020-01-01', periods=50, freq='D')
    series = {
        'l1': pd.Series(rng.normal(size=50), index=index),
        'l2': pd.Series(rng.normal(size=50), index=index)
    }
    exog = pd.DataFrame({'exog': np.arange(50, dtype=float)}, index=index)
    exog_pred = pd.DataFrame(
        {'exog': [50., np.nan, 52.]},
        index=pd.date_range(start='2020-02-20', periods=3, freq='D')
    )
    forecaster = ForecasterRecursiveMultiSeries(estimator, lags=3, encoding='ordinal')
    forecaster.fit(series=series, exog=exog)
    predictions = forecaster.predict(steps=3, exog=exog_pred, suppress_warnings=True)
    X_predict = forecaster.create_predict_X(
        steps=3, exog=exog_pred, suppress_warnings=True
    ).drop(columns='level')

    assert not predictions['pred'].isna().any()
    np.testing.assert_array_almost_equal(
        predictions['pred'].to_numpy(), forecaster.estimator.predict(X_predict)
    )


def test_predict_ValueError_when_unknown_level_with_ordinal_encoding_and_estimator_is_linear_model():
    """
    Test predict raises a ValueError naming `_level_skforecast` when a series
    not seen during training is predicted with `encoding='ordinal'`, which
    encodes it as NaN, and the estimator is a linear model. Before, the fast
    path of linear models returned NaN predictions.
    """
    series = pd.DataFrame({
        'l1': np.arange(50, dtype=float), 'l2': np.arange(50, 100, dtype=float)
    })
    last_window = pd.DataFrame(
        {'l3': [1., 2., 3.]}, index=pd.RangeIndex(start=47, stop=50)
    )
    forecaster = ForecasterRecursiveMultiSeries(
        LinearRegression(), lags=3, encoding='ordinal'
    )
    forecaster.fit(series=series)

    err_msg = re.escape(
        "Input X contains NaN in the predictors ['_level_skforecast'] of series "
        "['l3'] at step 1 (50). LinearRegression does not accept missing values "
        "encoded as NaN, so its predictions would be NaN. Predict the series not "
        "seen during training with `encoding='onehot'` or `encoding=None` (an "
        "ordinal encoding gives them NaN), or use an estimator that accepts "
        "them, for example HistGradientBoostingRegressor or LGBMRegressor."
    )
    with pytest.raises(ValueError, match=err_msg):
        forecaster.predict(
            steps=2, levels=['l3'], last_window=last_window, suppress_warnings=True
        )


def test_predict_output_when_allow_nan_predictions_and_exog_has_NaN():
    """
    Test predict output when `_allow_nan_predictions=True` (set only by
    multi-series backtesting) and `exog` has a missing value: the linear
    model returns NaN predictions for the series with the missing value from
    that step on, instead of raising, and the other series are predicted.
    """
    index = pd.date_range(start='2020-01-01', periods=50, freq='D')
    series = {
        'l1': pd.Series(np.arange(50, dtype=float), index=index),
        'l2': pd.Series(np.arange(50, 100, dtype=float), index=index)
    }
    exog = pd.DataFrame({'exog': np.arange(50, dtype=float)}, index=index)
    exog_pred = pd.DataFrame(
        {'exog': [50., 51., 52.]},
        index=pd.date_range(start='2020-02-20', periods=3, freq='D')
    )
    exog_pred_l2 = exog_pred.copy()
    exog_pred_l2.iloc[1, 0] = np.nan
    forecaster = ForecasterRecursiveMultiSeries(LinearRegression(), lags=3)
    forecaster.fit(series=series, exog=exog)
    forecaster._allow_nan_predictions = True
    predictions = forecaster.predict(
        steps=3, exog={'l1': exog_pred, 'l2': exog_pred_l2}, suppress_warnings=True
    )

    is_nan = predictions['pred'].isna().to_numpy()
    expected_is_nan = (
        (predictions['level'] == 'l2') & (predictions.index >= '2020-02-21')
    ).to_numpy()

    np.testing.assert_array_equal(is_nan, expected_is_nan)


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
def test_predict_ValueError_when_last_window_last_value_is_NaN_and_differentiation(
    estimator, method
):
    """
    Test predict methods raise a ValueError naming the series and the date
    when the last value of a series in `last_window` is NaN and
    `differentiation=1`. No predictor of the 2 steps reads it (`lags=[3]`),
    but the differentiation of that series is reverted from it, so all its
    predictions were NaN, with any estimator, without error.
    """
    forecaster = ForecasterRecursiveMultiSeries(
                     estimator=estimator, lags=[3], differentiation=1
                 )
    forecaster.fit(series=series_diff.iloc[:20], store_in_sample_residuals=True)
    last_window = series_diff.iloc[-6:].copy()
    last_window.iloc[-1, 0] = np.nan

    err_msg = re.escape(
        "The series 'l1' (or `last_window`) has missing values (NaN) at "
        "['2020-01-30 00:00:00']. With `differentiation`, the predictions are "
        "reverted to the original scale from the last value of the series, so "
        "all of them would be NaN, with any estimator. Fill the missing values "
        "of the series (or `last_window`)."
    )
    with pytest.raises(ValueError, match=err_msg):
        getattr(forecaster, method)(
            steps=2, last_window=last_window, suppress_warnings=True
        )


def test_predict_output_when_last_window_last_value_is_NaN_and_differentiation_and_allow_nan_predictions():
    """
    Test predict output when `_allow_nan_predictions=True` (set only by
    backtesting), the last value of a series in `last_window` is NaN and
    `differentiation=1`: all the predictions of that series are NaN, instead
    of raising, and the other series are predicted.
    """
    forecaster = ForecasterRecursiveMultiSeries(
                     estimator=HistGradientBoostingRegressor(max_iter=10, random_state=123),
                     lags=[3],
                     differentiation=1
                 )
    forecaster.fit(series=series_diff.iloc[:20])
    forecaster._allow_nan_predictions = True
    last_window = series_diff.iloc[-6:].copy()
    last_window.iloc[-1, 0] = np.nan
    predictions = forecaster.predict(
        steps=2, last_window=last_window, suppress_warnings=True
    )

    assert predictions.loc[predictions['level'] == 'l1', 'pred'].isna().all()
    assert not predictions.loc[predictions['level'] == 'l2', 'pred'].isna().any()


def test_predict_output_when_last_window_NaN_before_last_values_of_level_and_differentiation_dict():
    """
    Test predict output when `differentiation` is a dict with different
    orders and `last_window` has a NaN in the second last value of a series
    with order 1. All the series are checked at once with the maximum order
    (2), but the differentiation of that series is reverted only from its
    last value, so no error is raised and, with an estimator that accepts
    NaN, its predictions are not NaN.
    """
    forecaster = ForecasterRecursiveMultiSeries(
                     estimator=HistGradientBoostingRegressor(max_iter=10, random_state=123),
                     lags=[3],
                     differentiation={'l1': 1, 'l2': 2, '_unknown_level': 1}
                 )
    forecaster.fit(series=series_diff.iloc[:20])
    last_window = series_diff.iloc[-6:].copy()
    last_window.iloc[-2, 0] = np.nan
    predictions = forecaster.predict(
        steps=2, last_window=last_window, suppress_warnings=True
    )

    assert not predictions['pred'].isna().any()


@pytest.mark.parametrize(
    'dtype',
    ['bool', 'Int64', 'double[pyarrow]'],
    ids=lambda dtype: f'dtype: {dtype}'
)
@pytest.mark.parametrize(
    'exog_as_dict',
    [False, True],
    ids=lambda exog_as_dict: f'exog_as_dict: {exog_as_dict}'
)
def test_predict_output_when_exog_has_bool_nullable_or_pyarrow_column(exog_as_dict, dtype):
    """
    Test predict output when exog has a bool, nullable or pyarrow column next
    to a float column, with the same exog for all the series (DataFrame) and
    with a dict. The values of exog are float64 arrays, not object arrays,
    and the predictions are the same for all the dtypes.
    """
    if 'pyarrow' in dtype:
        pytest.importorskip('pyarrow')
    exog_2 = [1, 0, 0, 1, 1] * 10
    if dtype == 'bool':
        exog_2 = [bool(value) for value in exog_2]
    df_exog = pd.DataFrame({
        'exog_1': exog_wide_range['exog_1'].to_numpy(),
        'exog_2': pd.array(exog_2, dtype=dtype)
    })
    exog_predict = df_exog.iloc[:5].copy()
    exog_predict.index = pd.RangeIndex(start=50, stop=55)
    if exog_as_dict:
        exog_predict = {'l1': exog_predict, 'l2': exog_predict}

    forecaster = ForecasterRecursiveMultiSeries(LinearRegression(), lags=3)
    forecaster.fit(series=series_dict_range, exog=df_exog, suppress_warnings=True)
    exog_values_dict = forecaster._create_predict_inputs(
        steps=5, exog=exog_predict
    )[1]
    predictions = forecaster.predict(
        steps=5, exog=exog_predict, suppress_warnings=True
    )

    expected = pd.DataFrame(
                   data    = np.array([[0.48496974, 0.50582914],
                                       [0.47171787, 0.48922136],
                                       [0.57275975, 0.58670056],
                                       [0.59248905, 0.58510471],
                                       [0.55717747, 0.54866395]]),
                   index   = pd.RangeIndex(start=50, stop=55, step=1),
                   columns = ['l1', 'l2']
               )
    expected = expected_df_to_long_format(expected)

    assert all(
        exog_values.dtype == np.float64
        for exog_values in exog_values_dict.values()
    )
    pd.testing.assert_frame_equal(predictions, expected)


@pytest.mark.parametrize(
    'dtype',
    ['Int64', 'Float64', 'boolean'],
    ids=lambda dtype: f'dtype: {dtype}'
)
@pytest.mark.parametrize(
    'exog_as_dict',
    [False, True],
    ids=lambda exog_as_dict: f'exog_as_dict: {exog_as_dict}'
)
def test_predict_ValueError_when_nullable_exog_has_missing_values(exog_as_dict, dtype):
    """
    Test predict raises the ValueError of NaN in the predictors, not a
    TypeError, when a nullable column of exog next to a float column has a
    missing value and the estimator does not accept NaN.
    """
    exog_2 = [1, 0, 0, 1, 1] * 10
    if dtype == 'boolean':
        exog_2 = [bool(value) for value in exog_2]
    df_exog = pd.DataFrame({
        'exog_1': exog_wide_range['exog_1'].to_numpy(),
        'exog_2': pd.array(exog_2, dtype=dtype)
    })
    exog_predict = df_exog.iloc[:5].copy()
    exog_predict.index = pd.RangeIndex(start=50, stop=55)
    exog_predict.loc[51, 'exog_2'] = pd.NA
    if exog_as_dict:
        exog_predict = {'l1': exog_predict, 'l2': exog_predict}

    forecaster = ForecasterRecursiveMultiSeries(LinearRegression(), lags=3)
    forecaster.fit(series=series_dict_range, exog=df_exog, suppress_warnings=True)

    err_msg = re.escape(
        "Input X contains NaN in the predictors ['exog_2'] of series "
        "['l1', 'l2'] at step 2 (51)."
    )
    with pytest.raises(ValueError, match=err_msg):
        forecaster.predict(steps=5, exog=exog_predict, suppress_warnings=True)


@pytest.mark.parametrize(
    'dtype',
    ['Int64', 'Float64', 'boolean'],
    ids=lambda dtype: f'dtype: {dtype}'
)
def test_predict_output_when_HistGradientBoostingRegressor_and_nullable_exog_has_missing_values(dtype):
    """
    Test predict returns predictions without NaN when a nullable column of
    exog next to a float column has a missing value and the estimator accepts
    NaN.
    """
    exog_2 = [1, 0, 0, 1, 1] * 10
    if dtype == 'boolean':
        exog_2 = [bool(value) for value in exog_2]
    df_exog = pd.DataFrame({
        'exog_1': exog_wide_range['exog_1'].to_numpy(),
        'exog_2': pd.array(exog_2, dtype=dtype)
    })
    exog_predict = df_exog.iloc[:5].copy()
    exog_predict.index = pd.RangeIndex(start=50, stop=55)
    exog_predict.loc[51, 'exog_2'] = pd.NA

    forecaster = ForecasterRecursiveMultiSeries(
        HistGradientBoostingRegressor(random_state=123), lags=3
    )
    forecaster.fit(series=series_dict_range, exog=df_exog, suppress_warnings=True)
    predictions = forecaster.predict(
        steps=5, exog=exog_predict, suppress_warnings=True
    )

    assert predictions.shape == (10, 2)
    assert not predictions['pred'].isna().any()


@pytest.mark.parametrize(
    'categorical_features, cat_values',
    [(None, [10, 20, 30, 40, 50]),
     (['exog_cat_2'], [10, 20, 30, 40, 50]),
     (['exog_cat_2'], [0.1, 0.2, 0.3, 0.4, 0.5])],
    ids=['None, integers', 'list, integers', 'list, decimals']
)
def test_predict_output_when_category_exog_not_in_categorical_features(
    categorical_features, cat_values
):
    """
    Test predict output when an exogenous variable of dtype category, whose
    values (10, 20... or 0.1, 0.2...) are not its codes (0, 1...), is not
    included in `categorical_features`. The estimator receives its values in
    `fit` and in `predict`, so the predictions and the in-sample residuals are
    those obtained when the column is passed as a numeric column.
    """
    df_exog = pd.DataFrame(
        {'exog_1': exog_wide_range['exog_1'].to_numpy(),
         'exog_cat': pd.Categorical(cat_values * 10)}
    )
    if categorical_features is not None:
        df_exog['exog_cat_2'] = pd.Categorical(['a', 'b'] * 25)
    exog_predict = df_exog.copy()
    exog_predict.index = pd.RangeIndex(start=50, stop=100)
    numeric_dtype = type(cat_values[0])

    forecaster = ForecasterRecursiveMultiSeries(
                     estimator            = LGBMRegressor(
                                                random_state=123, verbose=-1,
                                                min_child_samples=5
                                            ),
                     lags                 = 3,
                     transformer_series   = None,
                     categorical_features = categorical_features
                 )
    forecaster.fit(
        series=series_wide_range, exog=df_exog, store_in_sample_residuals=True,
        suppress_warnings=True
    )
    predictions = forecaster.predict(steps=5, exog=exog_predict)

    forecaster_2 = ForecasterRecursiveMultiSeries(
                       estimator            = LGBMRegressor(
                                                  random_state=123, verbose=-1,
                                                  min_child_samples=5
                                              ),
                       lags                 = 3,
                       transformer_series   = None,
                       categorical_features = categorical_features
                   )
    forecaster_2.fit(
        series=series_wide_range, exog=df_exog.astype({'exog_cat': numeric_dtype}),
        store_in_sample_residuals=True
    )
    predictions_2 = forecaster_2.predict(
        steps=5, exog=exog_predict.astype({'exog_cat': numeric_dtype})
    )

    assert forecaster.in_sample_residuals_.keys() == forecaster_2.in_sample_residuals_.keys()
    for level in forecaster.in_sample_residuals_:
        np.testing.assert_array_equal(
            forecaster.in_sample_residuals_[level],
            forecaster_2.in_sample_residuals_[level]
        )
    pd.testing.assert_frame_equal(predictions, predictions_2)

    if categorical_features is None:
        expected = pd.DataFrame(
                       data = np.array([[0.2413741597, 0.6702828832],
                                        [0.2414664066, 0.3484745396],
                                        [0.60716893  , 0.3812666934],
                                        [0.7319796428, 0.6414308224],
                                        [0.6809769968, 0.8503834086]]),
                       index   = pd.RangeIndex(start=50, stop=55, step=1),
                       columns = ['1', '2']
                   )
        expected = expected_df_to_long_format(expected)

        pd.testing.assert_frame_equal(predictions, expected)


@pytest.mark.parametrize(
    "encoding",
    ["ordinal", "onehot", None],
    ids=lambda encoding: f"encoding: {encoding}"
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
def test_predict_output_when_catboost_in_wrapper_that_does_not_copy_X(
    wrapper, encoding
):
    """
    Test that predict with a CatBoostRegressor inside a wrapper that passes the
    prediction matrix to it without a copy (a Pipeline without a transformer
    that copies, TransformedTargetRegressor) returns the output of the same
    forecaster with the CatBoostRegressor alone. CatBoost leaves the matrix
    read-only and it is filled in place at each step, which raised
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
        forecaster = ForecasterRecursiveMultiSeries(
                         estimator = estimator,
                         lags      = 3,
                         encoding  = encoding
                     )
        forecaster.fit(series=series_wide_range, exog=exog_wide_range[['exog_1']])
        results[name] = forecaster.predict(
            steps=5, exog=exog_pred_wide_range[['exog_1']]
        )

    assert results["wrapper"].shape == (10, 2)
    pd.testing.assert_frame_equal(results["wrapper"], results["alone"])
