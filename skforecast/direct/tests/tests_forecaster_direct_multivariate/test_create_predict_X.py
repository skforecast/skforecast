# Unit test create_predict_X ForecasterDirectMultiVariate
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
from sklearn.compose import make_column_transformer, make_column_selector
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import HistGradientBoostingRegressor
from lightgbm import LGBMRegressor

from ....exceptions import DataTransformationWarning
from skforecast.utils import transform_numpy
from skforecast.preprocessing import RollingFeatures
from skforecast.direct import ForecasterDirectMultiVariate

# Fixtures
from .fixtures_forecaster_direct_multivariate import series
from .fixtures_forecaster_direct_multivariate import exog
from .fixtures_forecaster_direct_multivariate import exog_predict
from .fixtures_forecaster_direct_multivariate import data  # to test results when using differentiation

transformer_exog = ColumnTransformer(
                       [('scale', StandardScaler(), ['exog_1']),
                        ('onehot', OneHotEncoder(), ['exog_2'])],
                       remainder = 'passthrough',
                       verbose_feature_names_out = False
                   )


@pytest.mark.parametrize("steps", [[1, 2.0, 3], [1, 4.]], 
                         ids=lambda steps: f'steps: {steps}')
def test_create_predict_X_TypeError_when_steps_list_contain_floats(steps):
    """
    Test create_predict_X TypeError when steps is a list with floats.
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
        forecaster.create_predict_X(steps=steps)


def test_create_predict_X_NotFittedError_when_fitted_is_False():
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
        forecaster.create_predict_X(steps=5)


@pytest.mark.parametrize("steps", [3, [1, 2, 3], None], 
                         ids=lambda steps: f'steps: {steps}')
def test_create_predict_X_output(steps):
    """
    Test create_predict_X output.
    """
    forecaster = ForecasterDirectMultiVariate(
        estimator=LinearRegression(), level='l1', lags=3, steps=3, transformer_series=None
    )
    forecaster.fit(series=series)
    results = forecaster.create_predict_X(steps=steps)

    expected = pd.DataFrame(
        data = {
            'l1_lag_1': [0.61289453, 0.61289453, 0.61289453],
            'l1_lag_2': [0.51948512, 0.51948512, 0.51948512],
            'l1_lag_3': [0.98555979, 0.98555979, 0.98555979],
            'l2_lag_1': [0.34345601, 0.34345601, 0.34345601],
            'l2_lag_2': [0.2408559, 0.2408559, 0.2408559],
            'l2_lag_3': [0.39887629, 0.39887629, 0.39887629]
        },
        index = pd.RangeIndex(start=50, stop=53, step=1)
    )
    expected.insert(0, 'level', np.tile([forecaster.level], 3))
    
    pd.testing.assert_frame_equal(results, expected)


def test_create_predict_X_output_when_list_interspersed():
    """
    Test create_predict_X output when steps is
    a list with interspersed steps.
    """
    forecaster = ForecasterDirectMultiVariate(
        estimator=LinearRegression(), level='l2', lags=3, steps=5, transformer_series=None
    )
    forecaster.fit(series=series)
    results = forecaster.create_predict_X(steps=[1, 4])

    expected = pd.DataFrame(
        data = {
            'l1_lag_1': [0.61289453, 0.61289453],
            'l1_lag_2': [0.51948512, 0.51948512],
            'l1_lag_3': [0.98555979, 0.98555979],
            'l2_lag_1': [0.34345601, 0.34345601],
            'l2_lag_2': [0.2408559, 0.2408559],
            'l2_lag_3': [0.39887629, 0.39887629]
        },
        index = pd.Index([50, 53], dtype=int)
    )
    expected.index = expected.index.astype(results.index.dtype)
    expected.insert(0, 'level', np.tile([forecaster.level], 2))
    
    pd.testing.assert_frame_equal(results, expected)


def test_create_predict_X_output_when_different_lags():
    """
    Test create_predict_X output when different
    lags configuration for each series.
    """
    forecaster = ForecasterDirectMultiVariate(
        estimator=LinearRegression(), level='l2', lags={'l1': 5, 'l2': [1, 7]}, 
        steps=3, transformer_series=None
    )
    forecaster.fit(series=series)
    results = forecaster.create_predict_X(steps=3)

    expected = pd.DataFrame(
        data = {
            'l1_lag_1': [0.61289453, 0.61289453, 0.61289453],
            'l1_lag_2': [0.51948512, 0.51948512, 0.51948512],
            'l1_lag_3': [0.98555979, 0.98555979, 0.98555979],
            'l1_lag_4': [0.48303426, 0.48303426, 0.48303426],
            'l1_lag_5': [0.25045537, 0.25045537, 0.25045537],
            'l2_lag_1': [0.34345601, 0.34345601, 0.34345601],
            'l2_lag_7': [0.76254781, 0.76254781, 0.76254781]
        },
        index = pd.RangeIndex(start=50, stop=53, step=1)
    )
    expected.insert(0, 'level', np.tile([forecaster.level], 3))
    
    pd.testing.assert_frame_equal(results, expected)


def test_create_predict_X_output_when_lags_dict_with_None_in_level_lags():
    """
    Test create_predict_X output when lags is a 
    dict and level has None lags configuration.
    """
    forecaster = ForecasterDirectMultiVariate(
        estimator=LinearRegression(), level='l2', lags={'l1': 5, 'l2': None}, 
        steps=3, transformer_series=None
    )
    forecaster.fit(series=series)
    results = forecaster.create_predict_X(steps=3)

    expected = pd.DataFrame(
        data = {
            'l1_lag_1': [0.61289453, 0.61289453, 0.61289453],
            'l1_lag_2': [0.51948512, 0.51948512, 0.51948512],
            'l1_lag_3': [0.98555979, 0.98555979, 0.98555979],
            'l1_lag_4': [0.48303426, 0.48303426, 0.48303426],
            'l1_lag_5': [0.25045537, 0.25045537, 0.25045537]
        },
        index = pd.RangeIndex(start=50, stop=53, step=1)
    )
    expected.insert(0, 'level', np.tile([forecaster.level], 3))
    
    pd.testing.assert_frame_equal(results, expected)


def test_create_predict_X_output_when_lags_dict_with_None_but_no_in_level():
    """
    Test create_predict_X output when lags is a 
    dict with None values.
    """
    forecaster = ForecasterDirectMultiVariate(
        estimator=LinearRegression(), level='l1', lags={'l1': 5, 'l2': None}, 
        steps=3, transformer_series=None
    )
    forecaster.fit(series=series)
    results = forecaster.create_predict_X(steps=3)

    expected = pd.DataFrame(
        data = {
            'l1_lag_1': [0.61289453, 0.61289453, 0.61289453],
            'l1_lag_2': [0.51948512, 0.51948512, 0.51948512],
            'l1_lag_3': [0.98555979, 0.98555979, 0.98555979],
            'l1_lag_4': [0.48303426, 0.48303426, 0.48303426],
            'l1_lag_5': [0.25045537, 0.25045537, 0.25045537]
        },
        index = pd.RangeIndex(start=50, stop=53, step=1)
    )
    expected.insert(0, 'level', np.tile([forecaster.level], 3))
    
    pd.testing.assert_frame_equal(results, expected)


def test_create_predict_X_output_when_last_window():
    """
    Test create_predict_X output when external last_window.
    """
    forecaster = ForecasterDirectMultiVariate(
        estimator=LinearRegression(), level='l1', lags=3, steps=3, transformer_series=None
    )
    forecaster.fit(series=series)
    last_window = pd.DataFrame(
        data    = np.array([[0.98555979, 0.39887629],
                            [0.51948512, 0.2408559 ],
                            [0.61289453, 0.34345601]]),
        index   = pd.RangeIndex(start=47, stop=50, step=1),
        columns = ['l1', 'l2']
    )
    results = forecaster.create_predict_X(steps=[1, 2], last_window=last_window)

    expected = pd.DataFrame(
        data = {
            'l1_lag_1': [0.61289453, 0.61289453],
            'l1_lag_2': [0.51948512, 0.51948512],
            'l1_lag_3': [0.98555979, 0.98555979],
            'l2_lag_1': [0.34345601, 0.34345601],
            'l2_lag_2': [0.2408559, 0.2408559],
            'l2_lag_3': [0.39887629, 0.39887629]
        },
        index = pd.RangeIndex(start=50, stop=52, step=1)
    )
    expected.insert(0, 'level', np.tile([forecaster.level], 2))
    
    pd.testing.assert_frame_equal(results, expected)


def test_create_predict_X_output_when_exog():
    """
    Test create_predict_X output when exog.
    """
    forecaster = ForecasterDirectMultiVariate(
        estimator=LinearRegression(), level='l1', lags=3, steps=3, transformer_series=None
    )
    forecaster.fit(series=series.iloc[:40,], exog=exog.iloc[:40, 0])
    results = forecaster.create_predict_X(steps=None, exog=exog.iloc[40:43, 0])

    expected = (
        [np.array([[0.50183668, 0.94416002, 0.89338916, 
                    0.39818568, 0.30476807, 0.04359146, 0.09332671]]),
         np.array([[0.50183668, 0.94416002, 0.89338916, 
                    0.39818568, 0.30476807, 0.04359146, 0.29686078]]),
         np.array([[0.50183668, 0.94416002, 0.89338916, 
                    0.39818568, 0.30476807, 0.04359146, 0.92758424]])],
        [1, 2, 3],
        pd.RangeIndex(start=37, stop=40, step=1),
        ['l1_lag_1', 'l1_lag_2', 'l1_lag_3', 
         'l2_lag_1', 'l2_lag_2', 'l2_lag_3', 'exog_1']
    )

    expected = pd.DataFrame(
        data = {
            'l1_lag_1': [0.50183668, 0.50183668, 0.50183668],
            'l1_lag_2': [0.94416002, 0.94416002, 0.94416002],
            'l1_lag_3': [0.89338916, 0.89338916, 0.89338916],
            'l2_lag_1': [0.39818568, 0.39818568, 0.39818568],
            'l2_lag_2': [0.30476807, 0.30476807, 0.30476807],
            'l2_lag_3': [0.04359146, 0.04359146, 0.04359146],
            'exog_1':   [0.09332671, 0.29686078, 0.92758424]
        },
        index = pd.RangeIndex(start=40, stop=43, step=1)
    )
    expected.insert(0, 'level', np.tile([forecaster.level], 3))
    
    pd.testing.assert_frame_equal(results, expected)


def test_create_predict_X_output_with_transform_series():
    """
    Test create_predict_X output when StandardScaler.
    """
    forecaster = ForecasterDirectMultiVariate(
                     estimator          = LinearRegression(),
                     level              = 'l1',
                     lags               = 5,
                     steps              = 5,
                     transformer_series = StandardScaler()
                 )
    forecaster.fit(series=series)
    results = forecaster.create_predict_X()

    expected = pd.DataFrame(
        data = {
            'l1_lag_1': [0.47762884, 0.47762884, 0.47762884, 0.47762884, 0.47762884],
            'l1_lag_2': [0.07582436, 0.07582436, 0.07582436, 0.07582436, 0.07582436],
            'l1_lag_3': [2.08066403, 2.08066403, 2.08066403, 2.08066403, 2.08066403],
            'l1_lag_4': [-0.08097053, -0.08097053, -0.08097053, -0.08097053, -0.08097053],
            'l1_lag_5': [-1.08141835, -1.08141835, -1.08141835, -1.08141835, -1.08141835],
            'l2_lag_1': [-0.61148712, -0.61148712, -0.61148712, -0.61148712, -0.61148712],
            'l2_lag_2': [-1.00971677, -1.00971677, -1.00971677, -1.00971677, -1.00971677],
            'l2_lag_3': [-0.39638015, -0.39638015, -0.39638015, -0.39638015, -0.39638015],
            'l2_lag_4': [-1.35798666, -1.35798666, -1.35798666, -1.35798666, -1.35798666],
            'l2_lag_5': [0.74018589, 0.74018589, 0.74018589, 0.74018589, 0.74018589]
        },
        index = pd.RangeIndex(start=50, stop=55, step=1)
    )
    expected.insert(0, 'level', np.tile([forecaster.level], 5))
    
    pd.testing.assert_frame_equal(results, expected)


def test_create_predict_X_output_with_transform_series_as_dict():
    """
    Test create_predict_X output when transformer_series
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
    results = forecaster.create_predict_X()

    expected = pd.DataFrame(
        data = {
            'l1_lag_1': [0.47762884, 0.47762884, 0.47762884, 0.47762884, 0.47762884],
            'l1_lag_2': [0.07582436, 0.07582436, 0.07582436, 0.07582436, 0.07582436],
            'l1_lag_3': [2.08066403, 2.08066403, 2.08066403, 2.08066403, 2.08066403],
            'l1_lag_4': [-0.08097053, -0.08097053, -0.08097053, -0.08097053, -0.08097053],
            'l1_lag_5': [-1.08141835, -1.08141835, -1.08141835, -1.08141835, -1.08141835],
            'l2_lag_1': [0.33426983, 0.33426983, 0.33426983, 0.33426983, 0.33426983],
            'l2_lag_2': [0.22949344, 0.22949344, 0.22949344, 0.22949344, 0.22949344],
            'l2_lag_3': [0.39086564, 0.39086564, 0.39086564, 0.39086564, 0.39086564],
            'l2_lag_4': [0.13786173, 0.13786173, 0.13786173, 0.13786173, 0.13786173],
            'l2_lag_5': [0.68990237, 0.68990237, 0.68990237, 0.68990237, 0.68990237]
        },
        index = pd.RangeIndex(start=50, stop=55, step=1)
    )
    expected.insert(0, 'level', np.tile([forecaster.level], 5))
    
    pd.testing.assert_frame_equal(results, expected)


@pytest.mark.parametrize("n_jobs", [1, -1, 'auto'], 
                         ids=lambda n_jobs: f'n_jobs: {n_jobs}')
def test_create_predict_X_output_with_transform_series_and_transform_exog(n_jobs):
    """
    Test create_predict_X output when StandardScaler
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
    results = forecaster.create_predict_X(steps=[1, 2, 3, 4, 5], exog=exog_predict)

    expected = pd.DataFrame(
        data = {
            'l1_lag_1': [0.47762884, 0.47762884, 0.47762884, 0.47762884, 0.47762884],
            'l1_lag_2': [0.07582436, 0.07582436, 0.07582436, 0.07582436, 0.07582436],
            'l1_lag_3': [2.08066403, 2.08066403, 2.08066403, 2.08066403, 2.08066403],
            'l1_lag_4': [-0.08097053, -0.08097053, -0.08097053, -0.08097053, -0.08097053],
            'l1_lag_5': [-1.08141835, -1.08141835, -1.08141835, -1.08141835, -1.08141835],
            'l2_lag_1': [-0.61148712, -0.61148712, -0.61148712, -0.61148712, -0.61148712],
            'l2_lag_2': [-1.00971677, -1.00971677, -1.00971677, -1.00971677, -1.00971677],
            'l2_lag_3': [-0.39638015, -0.39638015, -0.39638015, -0.39638015, -0.39638015],
            'l2_lag_4': [-1.35798666, -1.35798666, -1.35798666, -1.35798666, -1.35798666],
            'l2_lag_5': [0.74018589, 0.74018589, 0.74018589, 0.74018589, 0.74018589],
            'exog_1': [-0.02551075, 0.51927383, -1.470801945, -1.38212079, -0.70392558],
            'exog_2_a': [1., 1., 1., 1., 1.],
            'exog_2_b': [0., 0., 0., 0., 0.]
        },
        index = pd.RangeIndex(start=50, stop=55, step=1)
    )
    expected.insert(0, 'level', np.tile([forecaster.level], 5))
    
    pd.testing.assert_frame_equal(results, expected)


def test_create_predict_X_output_when_categorical_features_native_implementation_HistGradientBoostingRegressor():
    """
    Test create_predict_X output when using HistGradientBoostingRegressor 
    and categorical variables.
    """
    df_exog = pd.DataFrame({
        'exog_1': exog['exog_1'],
        'exog_2': ['a', 'b', 'c', 'd', 'e'] * 10,
        'exog_3': pd.Categorical(['F', 'G', 'H', 'I', 'J'] * 10)}
    )
    
    exog_predict = df_exog.copy()
    exog_predict.index = pd.RangeIndex(start=50, stop=100)

    categorical_features = df_exog.select_dtypes(exclude=[np.number]).columns.tolist()
    transformer_exog = make_column_transformer(
                           (
                               OrdinalEncoder(
                                   dtype=int,
                                   handle_unknown="use_encoded_value",
                                   unknown_value=-1,
                                   encoded_missing_value=-1
                               ),
                               categorical_features
                           ),
                           remainder="passthrough",
                           verbose_feature_names_out=False,
                       ).set_output(transform="pandas")
    
    forecaster = ForecasterDirectMultiVariate(
                     estimator          = HistGradientBoostingRegressor(
                                              categorical_features = categorical_features,
                                              random_state         = 123
                                          ),
                     level              = 'l1',
                     lags               = 5,
                     steps              = 10,
                     transformer_series = None,
                     transformer_exog   = transformer_exog
                 )
    forecaster.fit(series=series, exog=df_exog)
    results = forecaster.create_predict_X(steps=10, exog=exog_predict)

    expected = pd.DataFrame(
        data = {
            'l1_lag_1': [0.61289453, 0.61289453, 0.61289453, 0.61289453, 0.61289453,
                         0.61289453, 0.61289453, 0.61289453, 0.61289453, 0.61289453],
            'l1_lag_2': [0.51948512, 0.51948512, 0.51948512, 0.51948512, 0.51948512,
                         0.51948512, 0.51948512, 0.51948512, 0.51948512, 0.51948512],
            'l1_lag_3': [0.98555979, 0.98555979, 0.98555979, 0.98555979, 0.98555979,
                         0.98555979, 0.98555979, 0.98555979, 0.98555979, 0.98555979],
            'l1_lag_4': [0.48303426, 0.48303426, 0.48303426, 0.48303426, 0.48303426,
                         0.48303426, 0.48303426, 0.48303426, 0.48303426, 0.48303426],
            'l1_lag_5': [0.25045537, 0.25045537, 0.25045537, 0.25045537, 0.25045537,
                         0.25045537, 0.25045537, 0.25045537, 0.25045537, 0.25045537],
            'l2_lag_1': [0.34345601, 0.34345601, 0.34345601, 0.34345601, 0.34345601,
                         0.34345601, 0.34345601, 0.34345601, 0.34345601, 0.34345601],
            'l2_lag_2': [0.2408559 , 0.2408559 , 0.2408559 , 0.2408559 , 0.2408559 ,
                         0.2408559 , 0.2408559 , 0.2408559 , 0.2408559 , 0.2408559 ],
            'l2_lag_3': [0.39887629, 0.39887629, 0.39887629, 0.39887629, 0.39887629,
                         0.39887629, 0.39887629, 0.39887629, 0.39887629, 0.39887629],
            'l2_lag_4': [0.15112745, 0.15112745, 0.15112745, 0.15112745, 0.15112745,
                         0.15112745, 0.15112745, 0.15112745, 0.15112745, 0.15112745],
            'l2_lag_5': [0.6917018 , 0.6917018 , 0.6917018 , 0.6917018 , 0.6917018 ,
                         0.6917018 , 0.6917018 , 0.6917018 , 0.6917018 , 0.6917018 ],
            'exog_2': [0., 1., 2., 3., 4., 0., 1., 2., 3., 4.],
            'exog_3': [0., 1., 2., 3., 4., 0., 1., 2., 3., 4.],
            'exog_1': [0.51312815, 0.66662455, 0.10590849, 0.13089495, 0.32198061,
                       0.66156434, 0.84650623, 0.55325734, 0.85445249, 0.38483781]
        },
        index = pd.RangeIndex(start=50, stop=60, step=1)
    ).astype({'exog_2': int, 'exog_3': int})
    expected.insert(0, 'level', np.tile([forecaster.level], 10))
    
    pd.testing.assert_frame_equal(results, expected)


def test_create_predict_X_when_categorical_features_auto_detect_LGBMRegressor():
    """
    Test create_predict_X when using LGBMRegressor and categorical variables.
    and categorical variables.
    """
    df_exog = pd.DataFrame({
        'exog_1': exog['exog_1'],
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
    
    forecaster = ForecasterDirectMultiVariate(
                     estimator          = LGBMRegressor(verbose=-1, random_state=123),
                     level              = 'l1',
                     lags               = 5,
                     steps              = 10,
                     transformer_series = None,
                     transformer_exog   = transformer_exog
                 )
    forecaster.fit(series=series, exog=df_exog)
    results = forecaster.create_predict_X(steps=10, exog=exog_predict)

    expected = pd.DataFrame(
        data = {
            'l1_lag_1': [0.61289453, 0.61289453, 0.61289453, 0.61289453, 0.61289453,
                         0.61289453, 0.61289453, 0.61289453, 0.61289453, 0.61289453],
            'l1_lag_2': [0.51948512, 0.51948512, 0.51948512, 0.51948512, 0.51948512,
                         0.51948512, 0.51948512, 0.51948512, 0.51948512, 0.51948512],
            'l1_lag_3': [0.98555979, 0.98555979, 0.98555979, 0.98555979, 0.98555979,
                         0.98555979, 0.98555979, 0.98555979, 0.98555979, 0.98555979],
            'l1_lag_4': [0.48303426, 0.48303426, 0.48303426, 0.48303426, 0.48303426,
                         0.48303426, 0.48303426, 0.48303426, 0.48303426, 0.48303426],
            'l1_lag_5': [0.25045537, 0.25045537, 0.25045537, 0.25045537, 0.25045537,
                         0.25045537, 0.25045537, 0.25045537, 0.25045537, 0.25045537],
            'l2_lag_1': [0.34345601, 0.34345601, 0.34345601, 0.34345601, 0.34345601,
                         0.34345601, 0.34345601, 0.34345601, 0.34345601, 0.34345601],
            'l2_lag_2': [0.2408559 , 0.2408559 , 0.2408559 , 0.2408559 , 0.2408559 ,
                         0.2408559 , 0.2408559 , 0.2408559 , 0.2408559 , 0.2408559 ],
            'l2_lag_3': [0.39887629, 0.39887629, 0.39887629, 0.39887629, 0.39887629,
                         0.39887629, 0.39887629, 0.39887629, 0.39887629, 0.39887629],
            'l2_lag_4': [0.15112745, 0.15112745, 0.15112745, 0.15112745, 0.15112745,
                         0.15112745, 0.15112745, 0.15112745, 0.15112745, 0.15112745],
            'l2_lag_5': [0.6917018 , 0.6917018 , 0.6917018 , 0.6917018 , 0.6917018 ,
                         0.6917018 , 0.6917018 , 0.6917018 , 0.6917018 , 0.6917018 ],
            'exog_2': [0., 1., 2., 3., 4., 0., 1., 2., 3., 4.],
            'exog_3': [0., 1., 2., 3., 4., 0., 1., 2., 3., 4.],
            'exog_1': [0.51312815, 0.66662455, 0.10590849, 0.13089495, 0.32198061,
                       0.66156434, 0.84650623, 0.55325734, 0.85445249, 0.38483781]
        },
        index = pd.RangeIndex(start=50, stop=60, step=1)
    )
    expected.insert(0, 'level', np.tile([forecaster.level], 10))
    
    pd.testing.assert_frame_equal(results, expected)


@pytest.mark.parametrize(
    'categorical_features',
    ['auto', ['exog_2', 'exog_3']],
    ids=lambda cf: f'categorical_features: {cf}'
)
def test_create_predict_X_when_categorical_features_auto_and_explicit_no_transformer_exog(
    categorical_features,
):
    """
    Test create_predict_X when using internal categorical encoding
    (`categorical_features='auto'` and explicit list) without `transformer_exog`.
    """
    df_exog = pd.DataFrame(
        {'exog_1': exog['exog_1'],
         'exog_2': ['a', 'b', 'c', 'd', 'e'] * 10,
         'exog_3': pd.Categorical(['F', 'G', 'H', 'I', 'J'] * 10)}
    )

    exog_pred = df_exog.copy()
    exog_pred.index = pd.RangeIndex(start=50, stop=100)

    forecaster = ForecasterDirectMultiVariate(
                     estimator            = LinearRegression(),
                     level                = 'l1',
                     lags                 = 5,
                     steps                = 10,
                     transformer_series   = None,
                     transformer_exog     = None,
                     categorical_features = categorical_features
                 )
    forecaster.fit(series=series, exog=df_exog)
    results = forecaster.create_predict_X(steps=10, exog=exog_pred)

    expected = pd.DataFrame(
        data = np.array([
                [0.61289453, 0.51948512, 0.98555979, 0.48303426, 0.25045537,
                 0.34345601, 0.2408559 , 0.39887629, 0.15112745, 0.6917018 ,
                 0.51312815, 0.        , 0.        ],
                [0.61289453, 0.51948512, 0.98555979, 0.48303426, 0.25045537,
                 0.34345601, 0.2408559 , 0.39887629, 0.15112745, 0.6917018 ,
                 0.66662455, 1.        , 1.        ],
                [0.61289453, 0.51948512, 0.98555979, 0.48303426, 0.25045537,
                 0.34345601, 0.2408559 , 0.39887629, 0.15112745, 0.6917018 ,
                 0.10590849, 2.        , 2.        ],
                [0.61289453, 0.51948512, 0.98555979, 0.48303426, 0.25045537,
                 0.34345601, 0.2408559 , 0.39887629, 0.15112745, 0.6917018 ,
                 0.13089495, 3.        , 3.        ],
                [0.61289453, 0.51948512, 0.98555979, 0.48303426, 0.25045537,
                 0.34345601, 0.2408559 , 0.39887629, 0.15112745, 0.6917018 ,
                 0.32198061, 4.        , 4.        ],
                [0.61289453, 0.51948512, 0.98555979, 0.48303426, 0.25045537,
                 0.34345601, 0.2408559 , 0.39887629, 0.15112745, 0.6917018 ,
                 0.66156434, 0.        , 0.        ],
                [0.61289453, 0.51948512, 0.98555979, 0.48303426, 0.25045537,
                 0.34345601, 0.2408559 , 0.39887629, 0.15112745, 0.6917018 ,
                 0.84650623, 1.        , 1.        ],
                [0.61289453, 0.51948512, 0.98555979, 0.48303426, 0.25045537,
                 0.34345601, 0.2408559 , 0.39887629, 0.15112745, 0.6917018 ,
                 0.55325734, 2.        , 2.        ],
                [0.61289453, 0.51948512, 0.98555979, 0.48303426, 0.25045537,
                 0.34345601, 0.2408559 , 0.39887629, 0.15112745, 0.6917018 ,
                 0.85445249, 3.        , 3.        ],
                [0.61289453, 0.51948512, 0.98555979, 0.48303426, 0.25045537,
                 0.34345601, 0.2408559 , 0.39887629, 0.15112745, 0.6917018 ,
                 0.38483781, 4.        , 4.        ]]),
        columns = ['l1_lag_1', 'l1_lag_2', 'l1_lag_3', 'l1_lag_4', 'l1_lag_5',
                   'l2_lag_1', 'l2_lag_2', 'l2_lag_3', 'l2_lag_4', 'l2_lag_5',
                   'exog_1', 'exog_2', 'exog_3'],
        index = pd.RangeIndex(start=50, stop=60, step=1)
    )
    expected.insert(0, 'level', np.tile([forecaster.level], 10))

    pd.testing.assert_frame_equal(results, expected)


def test_create_predict_X_when_categorical_features_auto_with_transformer_exog():
    """
    Test create_predict_X when using internal categorical encoding
    (`categorical_features='auto'`) together with `transformer_exog`
    (StandardScaler on numeric columns).
    """
    df_exog = pd.DataFrame(
        {'exog_1': exog['exog_1'],
         'exog_2': ['a', 'b', 'c', 'd', 'e'] * 10,
         'exog_3': pd.Categorical(['F', 'G', 'H', 'I', 'J'] * 10)}
    )

    exog_pred = df_exog.copy()
    exog_pred.index = pd.RangeIndex(start=50, stop=100)

    transformer_exog_cat = make_column_transformer(
                               (StandardScaler(), make_column_selector(dtype_include=np.number)),
                               remainder='passthrough',
                               verbose_feature_names_out=False,
                           ).set_output(transform='pandas')

    forecaster = ForecasterDirectMultiVariate(
                     estimator            = LinearRegression(),
                     level                = 'l1',
                     lags                 = 5,
                     steps                = 10,
                     transformer_series   = None,
                     transformer_exog     = transformer_exog_cat,
                     categorical_features = 'auto'
                 )
    forecaster.fit(series=series, exog=df_exog)
    results = forecaster.create_predict_X(steps=10, exog=exog_pred)

    expected = pd.DataFrame(
        data = np.array([
                [ 0.61289453,  0.51948512,  0.98555979,  0.48303426,  0.25045537,
                  0.34345601,  0.2408559 ,  0.39887629,  0.15112745,  0.6917018 ,
                 -0.02551075,  0.        ,  0.        ],
                [ 0.61289453,  0.51948512,  0.98555979,  0.48303426,  0.25045537,
                  0.34345601,  0.2408559 ,  0.39887629,  0.15112745,  0.6917018 ,
                  0.51927383,  1.        ,  1.        ],
                [ 0.61289453,  0.51948512,  0.98555979,  0.48303426,  0.25045537,
                  0.34345601,  0.2408559 ,  0.39887629,  0.15112745,  0.6917018 ,
                 -1.47080194,  2.        ,  2.        ],
                [ 0.61289453,  0.51948512,  0.98555979,  0.48303426,  0.25045537,
                  0.34345601,  0.2408559 ,  0.39887629,  0.15112745,  0.6917018 ,
                 -1.38212079,  3.        ,  3.        ],
                [ 0.61289453,  0.51948512,  0.98555979,  0.48303426,  0.25045537,
                  0.34345601,  0.2408559 ,  0.39887629,  0.15112745,  0.6917018 ,
                 -0.70392558,  4.        ,  4.        ],
                [ 0.61289453,  0.51948512,  0.98555979,  0.48303426,  0.25045537,
                  0.34345601,  0.2408559 ,  0.39887629,  0.15112745,  0.6917018 ,
                  0.5013143 ,  0.        ,  0.        ],
                [ 0.61289453,  0.51948512,  0.98555979,  0.48303426,  0.25045537,
                  0.34345601,  0.2408559 ,  0.39887629,  0.15112745,  0.6917018 ,
                  1.15770422,  1.        ,  1.        ],
                [ 0.61289453,  0.51948512,  0.98555979,  0.48303426,  0.25045537,
                  0.34345601,  0.2408559 ,  0.39887629,  0.15112745,  0.6917018 ,
                  0.1169145 ,  2.        ,  2.        ],
                [ 0.61289453,  0.51948512,  0.98555979,  0.48303426,  0.25045537,
                  0.34345601,  0.2408559 ,  0.39887629,  0.15112745,  0.6917018 ,
                  1.18590684,  3.        ,  3.        ],
                [ 0.61289453,  0.51948512,  0.98555979,  0.48303426,  0.25045537,
                  0.34345601,  0.2408559 ,  0.39887629,  0.15112745,  0.6917018 ,
                 -0.48083479,  4.        ,  4.        ]]),
        columns = ['l1_lag_1', 'l1_lag_2', 'l1_lag_3', 'l1_lag_4', 'l1_lag_5',
                   'l2_lag_1', 'l2_lag_2', 'l2_lag_3', 'l2_lag_4', 'l2_lag_5',
                   'exog_1', 'exog_2', 'exog_3'],
        index = pd.RangeIndex(start=50, stop=60, step=1)
    )
    expected.insert(0, 'level', np.tile([forecaster.level], 10))

    pd.testing.assert_frame_equal(results, expected)


def test_create_predict_X_when_with_exog_differentiation_is_1_and_transformer_series_steps_1():
    """
    Test create_predict_X when using LinearRegression as estimator and differentiation=1,
    steps=1.
    """

    end_train = '2003-03-01 23:59:00'
    arr = data.to_numpy(copy=True)
    series_diff = pd.DataFrame(
        {'l1': arr,
         'l2': arr * 1.6},
        index=data.index
    )

    # Simulated exogenous variable
    rng = np.random.default_rng(9876)
    exog_diff = pd.Series(
        rng.normal(loc=0, scale=1, size=len(data)), index=data.index, name='exog'
    )

    forecaster = ForecasterDirectMultiVariate(
                     estimator       = LinearRegression(),
                     level           = 'l1',
                     lags            = [1, 5],
                     steps           = 1,
                     transformer_series = None,
                     differentiation = 1
                 )
    forecaster.fit(series=series_diff.loc[:end_train], exog=exog_diff.loc[:end_train])
    results = forecaster.create_predict_X(exog=exog_diff.loc[end_train:])

    expected = pd.DataFrame(
        data = np.array([
            [0.07503713, -0.01018012, 0.12005941, -0.01628819, 1.16172882]]
        ),
        columns = ['l1_lag_1', 'l1_lag_5', 'l2_lag_1', 'l2_lag_5', 'exog'],
        index = pd.date_range(start='2003-04-01', periods=1, freq='MS')
    )
    expected.insert(0, 'level', np.tile([forecaster.level], 1))

    pd.testing.assert_frame_equal(results, expected)


def test_create_predict_X_when_with_exog_differentiation_is_1_and_transformer_series_steps_5():
    """
    Test create_predict_X when using LinearRegression as estimator and differentiation=1,
    steps=5.
    """

    end_train = '2003-03-01 23:59:00'
    arr = data.to_numpy(copy=True)
    series_diff = pd.DataFrame(
        {'l1': arr,
         'l2': arr * 1.6},
        index=data.index
    )

    # Simulated exogenous variable
    rng = np.random.default_rng(9876)
    exog_diff = pd.Series(
        rng.normal(loc=0, scale=1, size=len(data)), index=data.index, name='exog'
    )

    forecaster = ForecasterDirectMultiVariate(
                     estimator       = LinearRegression(),
                     level           = 'l1',
                     lags            = [1, 5],
                     steps           = 5,
                     transformer_series = None,
                     differentiation = 1
                 )
    forecaster.fit(series=series_diff.loc[:end_train], exog=exog_diff.loc[:end_train])
    results = forecaster.create_predict_X(exog=exog_diff.loc[end_train:])

    expected = pd.DataFrame(
        data = np.array([
            [0.07503713, -0.01018012, 0.12005941, -0.01628819, 1.16172882],
            [0.07503713, -0.01018012, 0.12005941, -0.01628819, 0.29468848],
            [0.07503713, -0.01018012, 0.12005941, -0.01628819, -0.4399757],
            [0.07503713, -0.01018012, 0.12005941, -0.01628819, 1.25008389],
            [0.07503713, -0.01018012, 0.12005941, -0.01628819, 1.37496887]]
        ),
        columns = ['l1_lag_1', 'l1_lag_5', 'l2_lag_1', 'l2_lag_5', 'exog'],
        index = pd.date_range(start='2003-04-01', periods=5, freq='MS')
    )
    expected.insert(0, 'level', np.tile([forecaster.level], 5))

    pd.testing.assert_frame_equal(results, expected)


def test_create_predict_X_output_when_differentiation_and_steps_not_consecutive_from_1():
    """
    Test create_predict_X when using LinearRegression as estimator and
    differentiation=1, with `steps` not consecutive from 1. The predictors of
    all the steps up to `max(steps)` are created internally, but only the rows
    of the requested steps are returned.
    """

    end_train = '2003-03-01 23:59:00'
    arr = data.to_numpy(copy=True)
    series_diff = pd.DataFrame(
        {'l1': arr,
         'l2': arr * 1.6},
        index=data.index
    )

    # Simulated exogenous variable
    rng = np.random.default_rng(9876)
    exog_diff = pd.Series(
        rng.normal(loc=0, scale=1, size=len(data)), index=data.index, name='exog'
    )

    forecaster = ForecasterDirectMultiVariate(
                     estimator          = LinearRegression(),
                     level              = 'l1',
                     lags               = [1, 5],
                     steps              = 5,
                     transformer_series = None,
                     differentiation    = 1
                 )
    forecaster.fit(series=series_diff.loc[:end_train], exog=exog_diff.loc[:end_train])
    results = forecaster.create_predict_X(
        steps=[1, 3, 5], exog=exog_diff.loc[end_train:]
    )

    expected = pd.DataFrame(
        data = np.array([
            [0.07503713, -0.01018012, 0.12005941, -0.01628819, 1.16172882],
            [0.07503713, -0.01018012, 0.12005941, -0.01628819, -0.4399757],
            [0.07503713, -0.01018012, 0.12005941, -0.01628819, 1.37496887]]
        ),
        columns = ['l1_lag_1', 'l1_lag_5', 'l2_lag_1', 'l2_lag_5', 'exog'],
        index = pd.DatetimeIndex(['2003-04-01', '2003-06-01', '2003-08-01'])
    )
    expected.insert(0, 'level', np.tile([forecaster.level], 3))

    pd.testing.assert_frame_equal(results, expected)


def test_create_predict_X_when_window_features_steps_1():
    """
    Test the output of create_predict_X when using window_features and exog
    with datetime index and steps=1.
    """
    y_datetime = pd.Series(
        np.arange(15), index=pd.date_range('2000-01-01', periods=15, freq='D'),
        name='y', dtype=float
    )
    exog_datetime = pd.Series(
        np.arange(100, 115), index=pd.date_range('2000-01-01', periods=15, freq='D'),
        name='exog', dtype=float
    )
    exog_datetime_pred = pd.Series(
        np.arange(115, 120), index=pd.date_range('2000-01-16', periods=5, freq='D'),
        name='exog', dtype=float
    )
    rolling = RollingFeatures(stats=['mean', 'median'], window_sizes=[5, 5])
    rolling_2 = RollingFeatures(stats='sum', window_sizes=[6])

    series_wf = pd.DataFrame(
        {'l1': y_datetime.values, 'l2': y_datetime.values * 1.5},
        index=y_datetime.index, dtype=float
    )

    forecaster = ForecasterDirectMultiVariate(
        estimator=LinearRegression(), level='l1', steps=1, lags=5,
        window_features=[rolling, rolling_2], transformer_series=None
    )
    forecaster.fit(series=series_wf, exog=exog_datetime)
    results = forecaster.create_predict_X(exog=exog_datetime_pred)

    expected = pd.DataFrame(
        data = np.array([
                    [14., 13., 12., 11., 10., 12., 12., 69.,
                     21., 19.5, 18., 16.5, 15., 18., 18., 103.5, 115.]]),
        index   = pd.date_range('2000-01-16', periods=1, freq='D'),
        columns = ['l1_lag_1', 'l1_lag_2', 'l1_lag_3', 'l1_lag_4', 'l1_lag_5',
                   'l1_roll_mean_5', 'l1_roll_median_5', 'l1_roll_sum_6',
                   'l2_lag_1', 'l2_lag_2', 'l2_lag_3', 'l2_lag_4', 'l2_lag_5',
                   'l2_roll_mean_5', 'l2_roll_median_5', 'l2_roll_sum_6', 'exog']
    )
    expected.insert(0, 'level', np.tile([forecaster.level], 1))

    pd.testing.assert_frame_equal(results, expected)


def test_create_predict_X_when_window_features_steps_10():
    """
    Test the output of create_predict_X when using window_features and exog
    with datetime index and steps=10.
    """
    y_datetime = pd.Series(
        np.arange(20), index=pd.date_range('2000-01-01', periods=20, freq='D'),
        name='y', dtype=float
    )
    exog_datetime = pd.DataFrame(
        {'exog_1': np.arange(100, 120, dtype=float),
         'exog_2': np.arange(200, 220, dtype=float)},
        index=pd.date_range('2000-01-01', periods=20, freq='D')
    )
    exog_datetime_pred = pd.DataFrame(
        {'exog_1': np.arange(120, 130, dtype=float),
         'exog_2': np.arange(220, 230, dtype=float)},
        index=pd.date_range('2000-01-21', periods=10, freq='D')
    )
    rolling = RollingFeatures(stats=['mean', 'median'], window_sizes=[5, 5])
    rolling_2 = RollingFeatures(stats='sum', window_sizes=[6])

    series_wf = pd.DataFrame(
        {'l1': y_datetime.values, 'l2': y_datetime.values * 1.5},
        index=y_datetime.index, dtype=float
    )

    forecaster = ForecasterDirectMultiVariate(
        estimator=LinearRegression(), level='l1', steps=10, lags=5,
        window_features=[rolling, rolling_2], transformer_series=None
    )
    forecaster.fit(series=series_wf, exog=exog_datetime)
    results = forecaster.create_predict_X(exog=exog_datetime_pred)

    expected = pd.DataFrame(
        data = np.array([
                    [19., 18., 17., 16., 15., 17., 17., 99.,
                     28.5, 27., 25.5, 24., 22.5, 25.5, 25.5, 148.5, 120., 220.],
                    [19., 18., 17., 16., 15., 17., 17., 99.,
                     28.5, 27., 25.5, 24., 22.5, 25.5, 25.5, 148.5, 121., 221.],
                    [19., 18., 17., 16., 15., 17., 17., 99.,
                     28.5, 27., 25.5, 24., 22.5, 25.5, 25.5, 148.5, 122., 222.],
                    [19., 18., 17., 16., 15., 17., 17., 99.,
                     28.5, 27., 25.5, 24., 22.5, 25.5, 25.5, 148.5, 123., 223.],
                    [19., 18., 17., 16., 15., 17., 17., 99.,
                     28.5, 27., 25.5, 24., 22.5, 25.5, 25.5, 148.5, 124., 224.],
                    [19., 18., 17., 16., 15., 17., 17., 99.,
                     28.5, 27., 25.5, 24., 22.5, 25.5, 25.5, 148.5, 125., 225.],
                    [19., 18., 17., 16., 15., 17., 17., 99.,
                     28.5, 27., 25.5, 24., 22.5, 25.5, 25.5, 148.5, 126., 226.],
                    [19., 18., 17., 16., 15., 17., 17., 99.,
                     28.5, 27., 25.5, 24., 22.5, 25.5, 25.5, 148.5, 127., 227.],
                    [19., 18., 17., 16., 15., 17., 17., 99.,
                     28.5, 27., 25.5, 24., 22.5, 25.5, 25.5, 148.5, 128., 228.],
                    [19., 18., 17., 16., 15., 17., 17., 99.,
                     28.5, 27., 25.5, 24., 22.5, 25.5, 25.5, 148.5, 129., 229.]]),
        index   = pd.date_range('2000-01-21', periods=10, freq='D'),
        columns = ['l1_lag_1', 'l1_lag_2', 'l1_lag_3', 'l1_lag_4', 'l1_lag_5',
                   'l1_roll_mean_5', 'l1_roll_median_5', 'l1_roll_sum_6',
                   'l2_lag_1', 'l2_lag_2', 'l2_lag_3', 'l2_lag_4', 'l2_lag_5',
                   'l2_roll_mean_5', 'l2_roll_median_5', 'l2_roll_sum_6',
                   'exog_1', 'exog_2']
    )
    expected.insert(0, 'level', np.tile([forecaster.level], 10))

    pd.testing.assert_frame_equal(results, expected)


def test_create_predict_X_when_window_features_and_lags_None_steps_10():
    """
    Test the output of create_predict_X when using window_features and exog
    with datetime index, lags=None and steps=10.
    """
    y_datetime = pd.Series(
        np.arange(20), index=pd.date_range('2000-01-01', periods=20, freq='D'),
        name='y', dtype=float
    )
    exog_datetime = pd.DataFrame(
        {'exog_1': np.arange(100, 120, dtype=float),
         'exog_2': np.arange(200, 220, dtype=float)},
        index=pd.date_range('2000-01-01', periods=20, freq='D')
    )
    exog_datetime_pred = pd.DataFrame(
        {'exog_1': np.arange(120, 130, dtype=float),
         'exog_2': np.arange(220, 230, dtype=float)},
        index=pd.date_range('2000-01-21', periods=10, freq='D')
    )
    rolling = RollingFeatures(stats=['mean', 'median'], window_sizes=[5, 5])
    rolling_2 = RollingFeatures(stats='sum', window_sizes=[6])

    series_wf = pd.DataFrame(
        {'l1': y_datetime.values, 'l2': y_datetime.values * 1.5},
        index=y_datetime.index, dtype=float
    )

    forecaster = ForecasterDirectMultiVariate(
        estimator=LinearRegression(), level='l1', steps=10, lags=None,
        window_features=[rolling, rolling_2], transformer_series=None
    )
    forecaster.fit(series=series_wf, exog=exog_datetime)
    results = forecaster.create_predict_X(exog=exog_datetime_pred)

    expected = pd.DataFrame(
        data = np.array([
                    [17., 17., 99., 25.5, 25.5, 148.5, 120., 220.],
                    [17., 17., 99., 25.5, 25.5, 148.5, 121., 221.],
                    [17., 17., 99., 25.5, 25.5, 148.5, 122., 222.],
                    [17., 17., 99., 25.5, 25.5, 148.5, 123., 223.],
                    [17., 17., 99., 25.5, 25.5, 148.5, 124., 224.],
                    [17., 17., 99., 25.5, 25.5, 148.5, 125., 225.],
                    [17., 17., 99., 25.5, 25.5, 148.5, 126., 226.],
                    [17., 17., 99., 25.5, 25.5, 148.5, 127., 227.],
                    [17., 17., 99., 25.5, 25.5, 148.5, 128., 228.],
                    [17., 17., 99., 25.5, 25.5, 148.5, 129., 229.]]),
        index   = pd.date_range('2000-01-21', periods=10, freq='D'),
        columns = ['l1_roll_mean_5', 'l1_roll_median_5', 'l1_roll_sum_6',
                   'l2_roll_mean_5', 'l2_roll_median_5', 'l2_roll_sum_6',
                   'exog_1', 'exog_2']
    )
    expected.insert(0, 'level', np.tile([forecaster.level], 10))

    pd.testing.assert_frame_equal(results, expected)


@pytest.mark.parametrize(
    'level',
    ['l1', 'l2'],
    ids=lambda level: f'level: {level}'
)
def test_create_predict_X_output_when_lags_dict_with_None_window_features_and_exog(level):
    """
    Test the output of create_predict_X when `lags` is a dict with None for one
    series and `window_features` are used. The series without lags only
    contributes its window features, being another series ('l1' as level) or
    the level ('l2'). The columns follow `X_train_features_names_out_` and the
    values are computed by hand from the last values of the training series:
    l1 = [..., 0.48303426, 0.98555979, 0.51948512, 0.61289453] and
    l2 = [..., 0.15112745, 0.39887629, 0.2408559, 0.34345601].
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
    results = forecaster.create_predict_X(exog=exog_predict['exog_1'])

    l1_lags = [0.61289453, 0.51948512, 0.98555979]
    l1_roll_mean_4 = (0.48303426 + 0.98555979 + 0.51948512 + 0.61289453) / 4
    l2_roll_mean_4 = (0.15112745 + 0.39887629 + 0.2408559 + 0.34345601) / 4
    expected = pd.DataFrame(
        data    = np.array([
                      [*l1_lags, l1_roll_mean_4, l2_roll_mean_4, 0.51312815],
                      [*l1_lags, l1_roll_mean_4, l2_roll_mean_4, 0.66662455],
                      [*l1_lags, l1_roll_mean_4, l2_roll_mean_4, 0.10590849]
                  ]),
        index   = pd.RangeIndex(start=50, stop=53, step=1),
        columns = ['l1_lag_1', 'l1_lag_2', 'l1_lag_3', 'l1_roll_mean_4',
                   'l2_roll_mean_4', 'exog_1']
    )
    expected.insert(0, 'level', np.tile([level], 3))

    pd.testing.assert_frame_equal(results, expected)
    assert results.columns[1:].tolist() == forecaster.X_train_features_names_out_


def test_create_predict_X_same_predictions_as_predict():
    """
    Test create_predict_X matrix returns the same predictions as predict method
    when passing to the estimator predict method.
    """

    end_train = '2003-03-01 23:59:00'
    arr = data.to_numpy(copy=True)
    series = pd.DataFrame(
        {'l1': arr,
         'l2': arr * 1.6},
        index=data.index
    )

    # Simulated exogenous variable
    rng = np.random.default_rng(9876)
    exog = pd.Series(
        rng.normal(loc=0, scale=1, size=len(data)), index=data.index, name='exog'
    )
    rolling = RollingFeatures(stats=['mean', 'median'], window_sizes=[5, 5])
    rolling_2 = RollingFeatures(stats='sum', window_sizes=[6])

    forecaster = ForecasterDirectMultiVariate(
                     estimator          = LinearRegression(),
                     level              = 'l1',
                     lags               = [1, 5],
                     window_features    = [rolling, rolling_2],
                     steps              = 6,
                     transformer_series = None,
                     transformer_exog   = None,
                     differentiation    = None
                 )
    forecaster.fit(series=series.loc[:end_train], exog=exog.loc[:end_train])
    X_predict = forecaster.create_predict_X(exog=exog.loc[end_train:]).drop(columns=['level'])

    for i, step in enumerate(forecaster.steps):
        results = forecaster.estimators_[step].predict(X_predict.iloc[[i]])
        expected = forecaster.predict(
            steps=[step], exog=exog.loc[end_train:]
        )[['pred']].to_numpy().item()

        np.testing.assert_array_almost_equal(results, expected, decimal=7)


def test_create_predict_X_same_predictions_as_predict_transformers():
    """
    Test create_predict_X matrix returns the same predictions as predict method
    when passing to the estimator predict method with transformation.
    """

    end_train = '2003-03-01 23:59:00'
    arr = data.to_numpy(copy=True)
    series = pd.DataFrame(
        {'l1': arr,
         'l2': arr * 1.6},
        index=data.index
    )

    # Simulated exogenous variable
    rng = np.random.default_rng(9876)
    exog = pd.Series(
        rng.normal(loc=0, scale=1, size=len(data)), index=data.index, name='exog'
    )
    rolling = RollingFeatures(stats=['mean', 'median'], window_sizes=[5, 5])
    rolling_2 = RollingFeatures(stats='sum', window_sizes=[6])

    forecaster = ForecasterDirectMultiVariate(
                     estimator          = LinearRegression(),
                     level              = 'l1',
                     lags               = [1, 5],
                     window_features    = [rolling, rolling_2],
                     steps              = 6,
                     transformer_series = StandardScaler(),
                     transformer_exog   = StandardScaler(),
                     differentiation    = None
                 )
    forecaster.fit(series=series.loc[:end_train], exog=exog.loc[:end_train])

    warn_msg = re.escape(
        "The output matrix is in the transformed scale due to the "
        "inclusion of transformations or differentiation in the Forecaster. "
        "As a result, any predictions generated using this matrix will also "
        "be in the transformed scale. Please refer to the documentation "
        "for more details: "
        "https://skforecast.org/latest/user_guides/training-and-prediction-matrices.html"
    )
    with pytest.warns(DataTransformationWarning, match = warn_msg):
        X_predict = forecaster.create_predict_X(exog=exog.loc[end_train:]).drop(columns=['level'])

    for i, step in enumerate(forecaster.steps):
        results = forecaster.estimators_[step].predict(X_predict.iloc[[i]])
        results = transform_numpy(
                      array             = results,
                      transformer       = forecaster.transformer_series_[forecaster.level],
                      fit               = False,
                      inverse_transform = True
                  )
        expected = forecaster.predict(steps=[step], exog=exog.loc[end_train:])[['pred']].to_numpy().item()
        np.testing.assert_array_almost_equal(results, expected, decimal=7)


def test_create_predict_X_same_predictions_as_predict_transformers_diff():
    """
    Test create_predict_X matrix returns the same predictions as predict method
    when passing to the estimator predict method with transformation and differentiation.
    """

    end_train = '2003-03-01 23:59:00'
    arr = data.to_numpy(copy=True)
    series = pd.DataFrame(
        {'l1': arr,
         'l2': arr * 1.6},
        index=data.index
    )

    # Simulated exogenous variable
    rng = np.random.default_rng(9876)
    exog = pd.Series(
        rng.normal(loc=0, scale=1, size=len(data)), index=data.index, name='exog'
    )
    rolling = RollingFeatures(stats=['mean', 'median'], window_sizes=[5, 5])
    rolling_2 = RollingFeatures(stats='sum', window_sizes=[6])

    forecaster = ForecasterDirectMultiVariate(
                     estimator          = LinearRegression(),
                     level              = 'l1',
                     lags               = [1, 5],
                     window_features    = [rolling, rolling_2],
                     steps              = 6,
                     transformer_series = StandardScaler(),
                     transformer_exog   = StandardScaler(),
                     differentiation    = 1
                 )
    forecaster.fit(series=series.loc[:end_train], exog=exog.loc[:end_train])

    warn_msg = re.escape(
        "The output matrix is in the transformed scale due to the "
        "inclusion of transformations or differentiation in the Forecaster. "
        "As a result, any predictions generated using this matrix will also "
        "be in the transformed scale. Please refer to the documentation "
        "for more details: "
        "https://skforecast.org/latest/user_guides/training-and-prediction-matrices.html"
    )
    with pytest.warns(DataTransformationWarning, match = warn_msg):
        X_predict = forecaster.create_predict_X(exog=exog.loc[end_train:]).drop(columns=['level'])

    # Reverting the differentiation needs the predictions of all the previous
    # steps, so all the rows are predicted before reverting it.
    results = np.concatenate([
        forecaster.estimators_[step].predict(X_predict.iloc[[i]])
        for i, step in enumerate(forecaster.steps)
    ])
    results = forecaster.differentiator_[forecaster.level].inverse_transform_next_window(results)
    results = transform_numpy(
                  array             = results,
                  transformer       = forecaster.transformer_series_[forecaster.level],
                  fit               = False,
                  inverse_transform = True
              )

    for i, step in enumerate(forecaster.steps):
        expected = forecaster.predict(steps=[step], exog=exog.loc[end_train:])[['pred']].to_numpy().item()
        np.testing.assert_array_almost_equal(results[i], expected, decimal=7)
