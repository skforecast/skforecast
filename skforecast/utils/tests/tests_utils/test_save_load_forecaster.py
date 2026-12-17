# Unit test save_forecaster and load_forecaster
# ==============================================================================
import os
import re
import sys
import json
import zipfile
import functools
import importlib.util
import zoneinfo
import joblib
import pickle
import pytest
import inspect
import numpy as np
import pandas as pd
import warnings
from sklearn.compose import make_column_transformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import StackingRegressor
from sklearn.feature_selection import SelectKBest
from sklearn.feature_selection import f_regression
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import SplineTransformer
from sklearn.preprocessing import StandardScaler
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from catboost import CatBoostRegressor
import skops
import skops.io
from skops.io.exceptions import UntrustedTypesFoundException

from .... import __version__
from ....recursive import ForecasterRecursive
from ....recursive import ForecasterRecursiveMultiSeries
from ....recursive import ForecasterRecursiveClassifier
from ....recursive import ForecasterStats
from ....recursive import ForecasterEquivalentDate
from ....direct import ForecasterDirect
from ....direct import ForecasterDirectMultiVariate
from ....foundation import ForecasterFoundation, FoundationModel
from ....foundation.tests.tests_forecaster_foundation.fixtures_forecaster_foundation import (
    FakePipeline,
)
from ....stats import Arima
from ....preprocessing import RollingFeatures
from ....preprocessing import RollingFeaturesClassification
from ... import save_forecaster
from ... import load_forecaster
from ... import _save_load as save_load_module
from ....exceptions import SkforecastVersionWarning, SaveLoadSkforecastWarning
from ..._pandas_compat import PANDAS_GE_3


def custom_weights(y):  # pragma: no cover
    """
    """
    return np.ones(len(y))


def custom_weights2(y):  # pragma: no cover
    """
    """
    return np.arange(1, len(y) + 1)


MIN_WEIGHT = 0.5


def custom_weights_min_weight(y):  # pragma: no cover
    """
    """
    return np.maximum(np.arange(len(y)), MIN_WEIGHT)


def custom_weights_scale(y, scale):  # pragma: no cover
    """
    """
    return np.ones(len(y)) * scale


class CustomWeights:  # pragma: no cover
    def __call__(self, y):
        return np.ones(len(y))


class NotSerializableWeights:  # pragma: no cover
    """
    Weight function that cannot be pickled.
    """
    def __call__(self, y):
        return np.ones(len(y))

    def __reduce_ex__(self, protocol):
        raise TypeError("cannot pickle 'NotSerializableWeights' object")


# Function whose source code is not available (as one defined in the Python
# console)
_no_source_namespace = {'np': np}
exec(
    "def custom_weights_no_source(y):\n    return np.ones(len(y))\n",
    _no_source_namespace
)
custom_weights_no_source = _no_source_namespace['custom_weights_no_source']


def summary_instance_attribute():  # pragma: no cover
    """
    Function stored as the instance attribute `summary` of a forecaster, which
    `load_forecaster` must not call.
    """
    raise AssertionError("The instance attribute `summary` was called.")


class UserWindowFeature:  # pragma: no cover
    def __init__(self, window_sizes, features_names):
        self.window_sizes = window_sizes
        self.features_names = features_names

    def transform_batch(self):
        pass

    def transform(self):
        pass


def test_save_and_load_forecaster_persistence():
    """ 
    Test if a loaded forecaster is exactly the same as the original one.
    """
    forecaster = ForecasterRecursive(
        estimator=LinearRegression(), lags=3, transformer_y=StandardScaler()
    )
    rng = np.random.default_rng(12345)
    y = pd.Series(rng.normal(size=100))
    forecaster.fit(y=y)
    save_forecaster(forecaster=forecaster, file_name='forecaster.joblib', verbose=True)
    forecaster_loaded = load_forecaster(file_name='forecaster.joblib', verbose=True)
    os.remove('forecaster.joblib')

    for key in vars(forecaster).keys():
    
        attribute_forecaster = forecaster.__getattribute__(key)
        attribute_forecaster_loaded = forecaster_loaded.__getattribute__(key)

        if key in ['estimator', 'binner', 'transformer_y', 'transformer_exog', 'categorical_encoder']:
            assert joblib.hash(attribute_forecaster) == joblib.hash(attribute_forecaster_loaded)
        elif isinstance(attribute_forecaster, np.ndarray):
            np.testing.assert_array_almost_equal(attribute_forecaster, attribute_forecaster_loaded)
        elif isinstance(attribute_forecaster, pd.Series):
            pd.testing.assert_series_equal(attribute_forecaster, attribute_forecaster_loaded)
        elif isinstance(attribute_forecaster, pd.DataFrame):
            pd.testing.assert_frame_equal(attribute_forecaster, attribute_forecaster_loaded)
        elif isinstance(attribute_forecaster, pd.Index):
            pd.testing.assert_index_equal(attribute_forecaster, attribute_forecaster_loaded)
        elif isinstance(attribute_forecaster, dict):
            assert attribute_forecaster.keys() == attribute_forecaster_loaded.keys()
            for k in attribute_forecaster.keys():
                if isinstance(attribute_forecaster[k], np.ndarray):
                    np.testing.assert_array_almost_equal(attribute_forecaster[k], attribute_forecaster_loaded[k])
                elif isinstance(attribute_forecaster[k], pd.Series):
                    pd.testing.assert_series_equal(attribute_forecaster[k], attribute_forecaster_loaded[k])
                elif isinstance(attribute_forecaster[k], pd.DataFrame):
                    pd.testing.assert_frame_equal(attribute_forecaster[k], attribute_forecaster_loaded[k])
                elif isinstance(attribute_forecaster[k], pd.Index):
                    pd.testing.assert_index_equal(attribute_forecaster[k], attribute_forecaster_loaded[k])
                else:
                    assert attribute_forecaster[k] == attribute_forecaster_loaded[k]
        else:
            assert attribute_forecaster == attribute_forecaster_loaded


def test_save_and_load_forecaster_SkforecastVersionWarning():
    """ 
    Test warning used to notify that the skforecast version installed in the 
    environment differs from the version used to create the forecaster.
    """
    forecaster = ForecasterRecursive(estimator=LinearRegression(), lags=3)
    rng = np.random.default_rng(123)
    y = pd.Series(rng.normal(size=100))
    forecaster.fit(y=y)
    forecaster.skforecast_version = '0.0.0'
    save_forecaster(forecaster=forecaster, file_name='forecaster.joblib', verbose=False)

    warn_msg = re.escape(
        f"The skforecast version installed in the environment differs "
        f"from the version used to create the forecaster.\n"
        f"    Installed Version  : {__version__}\n"
        f"    Forecaster Version : 0.0.0\n"
        f"This may create incompatibilities when using the library."
    )
    with pytest.warns(SkforecastVersionWarning, match = warn_msg):
        load_forecaster(file_name='forecaster.joblib', verbose=False)
        os.remove('forecaster.joblib')


def _simulate_main_namespace(monkeypatch, funcs):
    """
    Make `funcs` look as if they were defined in the '__main__' namespace
    (e.g. a notebook), so save_forecaster treats them as needing export, while
    keeping them findable by joblib/pickle within the test process.
    """
    import __main__
    for fun in set(funcs):
        monkeypatch.setattr(__main__, fun.__name__, fun, raising=False)
        monkeypatch.setattr(fun, '__module__', '__main__')


@pytest.mark.parametrize("weight_func",
                         [custom_weights,
                          {'serie_1': custom_weights,
                           'serie_2': custom_weights2},
                          {'serie_1': custom_weights}],
                         ids = lambda func: f'type: {type(func)}')
def test_save_forecaster_save_custom_functions(weight_func, monkeypatch):
    """
    Test custom functions defined in '__main__' are saved as .py files.
    """
    series = pd.DataFrame(
        {'serie_1': np.random.normal(size=20),
         'serie_2': np.random.normal(size=20)}
    ).to_dict(orient='series')

    forecaster = ForecasterRecursiveMultiSeries(
                     estimator          = LinearRegression(),
                     lags               = 5,
                     weight_func        = weight_func,
                     transformer_series = StandardScaler()
                 )
    forecaster.fit(series=series)

    weight_functions = (
        list(weight_func.values()) if isinstance(weight_func, dict) else [weight_func]
    )
    _simulate_main_namespace(monkeypatch, weight_functions)

    warn_msg = re.escape(
        "Custom function(s) used to create weights are defined in the "
        "'__main__' namespace and have been saved as:"
    )
    with pytest.warns(SaveLoadSkforecastWarning, match = warn_msg):
        save_forecaster(
            forecaster=forecaster, file_name='forecaster.joblib', save_custom_functions=True
        )
    load_forecaster(file_name='forecaster.joblib', verbose=True)
    os.remove('forecaster.joblib')

    for fun in set(weight_functions):
        weight_func_file = fun.__name__ + '.py'
        assert os.path.exists(weight_func_file)
        with open(weight_func_file, 'r') as file:
            assert file.read() == "import numpy as np\n\n\n" + inspect.getsource(fun)
        os.remove(weight_func_file)


def test_save_forecaster_save_custom_functions_next_to_forecaster_file(
    tmp_path, monkeypatch
):
    """
    Test that the .py files of the custom functions defined in '__main__' are
    saved in the folder of the forecaster file, not in the working directory.
    """
    monkeypatch.chdir(tmp_path)
    (tmp_path / 'models').mkdir()
    forecaster = ForecasterRecursive(
        estimator=LinearRegression(), lags=3, weight_func=custom_weights
    )
    _simulate_main_namespace(monkeypatch, [custom_weights])

    expected_file = os.path.join('models', 'custom_weights.py')
    warn_msg = re.escape(
        f"Custom function(s) used to create weights are defined in the '__main__' "
        f"namespace and have been saved as: '{expected_file}'."
    )
    with pytest.warns(SaveLoadSkforecastWarning, match=warn_msg):
        save_forecaster(
            forecaster=forecaster, file_name=os.path.join('models', 'forecaster.joblib')
        )

    assert os.listdir(tmp_path) == ['models']
    assert sorted(os.listdir(tmp_path / 'models')) == [
        'custom_weights.py', 'forecaster.joblib'
    ]


@pytest.mark.parametrize(
    "weight_func, warn_msg, expected_files",
    [
        (
            functools.partial(custom_weights_scale, scale=2),
            "Custom function(s) used to create weights are defined in the "
            "'__main__' namespace and have been saved as: 'custom_weights_scale.py'.",
            ['custom_weights_scale.py', 'forecaster.joblib'],
        ),
        (
            CustomWeights(),
            "Custom callable(s) used to create weights are defined in the "
            "'__main__' namespace but cannot be saved as .py files (lambda "
            "functions, callable objects or functions whose source code is not "
            "available, e.g. defined in the Python console): 'CustomWeights'. "
            "Define them as named functions, or save the forecaster with "
            "backend='cloudpickle', which stores them in the file.",
            ['forecaster.joblib'],
        ),
        (
            custom_weights_no_source,
            "Custom callable(s) used to create weights are defined in the "
            "'__main__' namespace but cannot be saved as .py files (lambda "
            "functions, callable objects or functions whose source code is not "
            "available, e.g. defined in the Python console): "
            "'custom_weights_no_source'. Define them as named functions, or save "
            "the forecaster with backend='cloudpickle', which stores them in the "
            "file.",
            ['forecaster.joblib'],
        ),
    ],
    ids=['partial', 'callable_object', 'no_source']
)
def test_save_forecaster_save_custom_functions_partial_and_callable_object(
    weight_func, warn_msg, expected_files, tmp_path, monkeypatch
):
    """
    Test that a functools.partial of a function defined in '__main__' saves the
    .py file of that function, and that a callable object or a function whose
    source code is not available defined in '__main__' is not saved as a .py
    file and raises a SaveLoadSkforecastWarning instead of failing.
    """
    monkeypatch.chdir(tmp_path)
    forecaster = ForecasterRecursive(
        estimator=LinearRegression(), lags=3, weight_func=weight_func
    )
    forecaster.fit(y=pd.Series(np.arange(20, dtype=float)))
    _simulate_main_namespace(
        monkeypatch, [custom_weights_scale, CustomWeights, custom_weights_no_source]
    )

    with pytest.warns(SaveLoadSkforecastWarning, match=re.escape(warn_msg)):
        save_forecaster(forecaster=forecaster, file_name='forecaster.joblib')

    assert sorted(os.listdir(tmp_path)) == expected_files


def test_save_forecaster_exported_weight_func_works_on_its_own(
    tmp_path, monkeypatch
):
    """
    Test that the .py file of a custom function defined in '__main__' includes
    the imports it uses, so it can be imported and called in a new session
    (e.g. to refit the loaded forecaster).
    """
    monkeypatch.chdir(tmp_path)
    forecaster = ForecasterRecursive(
        estimator=LinearRegression(), lags=3, weight_func=custom_weights
    )
    _simulate_main_namespace(monkeypatch, [custom_weights])

    with pytest.warns(SaveLoadSkforecastWarning):
        save_forecaster(forecaster=forecaster, file_name='forecaster.joblib')

    spec = importlib.util.spec_from_file_location(
        'custom_weights', tmp_path / 'custom_weights.py'
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    np.testing.assert_array_equal(module.custom_weights(np.arange(4)), np.ones(4))


def test_save_forecaster_warning_when_weight_func_uses_objects_not_saved(
    tmp_path, monkeypatch
):
    """
    Test SaveLoadSkforecastWarning when a custom function defined in '__main__'
    uses global variables that cannot be written as an import in its .py file.
    """
    monkeypatch.chdir(tmp_path)
    forecaster = ForecasterRecursive(
        estimator=LinearRegression(), lags=3, weight_func=custom_weights_min_weight
    )
    _simulate_main_namespace(monkeypatch, [custom_weights_min_weight])

    warn_msg = re.escape(
        "The custom function 'custom_weights_min_weight' uses objects defined "
        "outside its body that cannot be saved in 'custom_weights_min_weight.py': "
        "'MIN_WEIGHT'. Define them inside the function, or save the forecaster "
        "with backend='cloudpickle', which stores the function together with the "
        "objects it uses."
    )
    with pytest.warns(SaveLoadSkforecastWarning, match=warn_msg):
        save_forecaster(forecaster=forecaster, file_name='forecaster.joblib')


@pytest.mark.parametrize("weight_func",
                         [custom_weights,
                          {'serie_1': custom_weights,
                           'serie_2': custom_weights2}],
                         ids = ['func: function', 'func: dict of functions'])
def test_save_forecaster_warning_dont_save_custom_functions(weight_func, monkeypatch):
    """
    Test SaveLoadSkforecastWarning when '__main__' custom functions are not saved.
    """
    forecaster = ForecasterRecursiveMultiSeries(
                     estimator   = LinearRegression(),
                     lags        = 5,
                     weight_func = weight_func
                 )

    weight_functions = (
        list(weight_func.values()) if isinstance(weight_func, dict) else [weight_func]
    )
    _simulate_main_namespace(monkeypatch, weight_functions)

    warn_msg = re.escape(
        "Custom function(s) used to create weights are defined in the "
        "'__main__' namespace and have not been saved. To save them "
        "automatically, set `save_custom_functions=True`."
    )
    with pytest.warns(SaveLoadSkforecastWarning, match = warn_msg):
        save_forecaster(
            forecaster=forecaster, file_name='forecaster.joblib', save_custom_functions=False
        )
        os.remove('forecaster.joblib')


@pytest.mark.parametrize("save_custom_functions",
                         [True, False],
                         ids = lambda v: f'save_custom_functions: {v}')
def test_save_forecaster_module_weight_func_no_py_no_warning(save_custom_functions):
    """
    Test that a weight_func imported from a module is not exported as a .py file
    and raises no SaveLoadSkforecastWarning (joblib/pickle restore it by reference).
    """
    series = pd.DataFrame(
        {'serie_1': np.random.normal(size=20),
         'serie_2': np.random.normal(size=20)}
    ).to_dict(orient='series')

    forecaster = ForecasterRecursiveMultiSeries(
                     estimator   = LinearRegression(),
                     lags        = 5,
                     weight_func = custom_weights
                 )
    forecaster.fit(series=series)

    with warnings.catch_warnings():
        warnings.simplefilter('error', SaveLoadSkforecastWarning)
        save_forecaster(
            forecaster=forecaster,
            file_name='forecaster.joblib',
            save_custom_functions=save_custom_functions,
        )

    assert not os.path.exists('custom_weights.py')
    os.remove('forecaster.joblib')


def test_save_load_forecaster_module_weight_func_round_trip():
    """
    Test that a weight_func imported from a module round-trips without a manual
    import, returning the same module-level function object.
    """
    series = pd.DataFrame(
        {'serie_1': np.random.normal(size=20),
         'serie_2': np.random.normal(size=20)}
    ).to_dict(orient='series')

    forecaster = ForecasterRecursiveMultiSeries(
                     estimator   = LinearRegression(),
                     lags        = 5,
                     weight_func = custom_weights
                 )
    forecaster.fit(series=series)

    save_forecaster(forecaster=forecaster, file_name='forecaster.joblib')
    forecaster_loaded = load_forecaster(file_name='forecaster.joblib', verbose=False)
    os.remove('forecaster.joblib')

    assert forecaster_loaded.weight_func is custom_weights


def test_save_forecaster_warning_when_user_defined_window_features():
    """
    Test SaveLoadSkforecastWarning when user-defined window features.
    """

    window_features = UserWindowFeature(
        window_sizes=[1, 2], features_names=['feature_1', 'feature_2']
    )
    forecaster = ForecasterRecursiveMultiSeries(
                     estimator       = LinearRegression(),
                     lags            = 5,
                     window_features = window_features
                 )

    warn_msg = re.escape(
        "The Forecaster includes custom user-defined classes in the "
        "`window_features` argument. These classes are not saved automatically "
        "when saving the Forecaster. Please ensure you save these classes "
        "manually and import them before loading the Forecaster.\n"
        "    Custom classes: " + ', '.join({'UserWindowFeature'}),
    )
    with pytest.warns(SaveLoadSkforecastWarning, match = warn_msg):
        save_forecaster(
            forecaster=forecaster, file_name='forecaster.joblib', save_custom_functions=False
        )
        os.remove('forecaster.joblib')


@pytest.mark.parametrize(
    "forecaster",
    [
        ForecasterRecursive(
            estimator=LinearRegression(),
            lags=3,
            window_features=RollingFeatures(stats=['mean'], window_sizes=3)
        ),
        ForecasterRecursiveClassifier(
            estimator=LogisticRegression(),
            lags=3,
            window_features=RollingFeaturesClassification(
                stats=['proportion'], window_sizes=3
            )
        ),
    ],
    ids=['RollingFeatures', 'RollingFeaturesClassification']
)
def test_save_forecaster_no_warning_when_skforecast_window_features(
    forecaster, tmp_path
):
    """
    Test that no SaveLoadSkforecastWarning is raised when the window features
    are skforecast classes, since they do not need to be saved by the user.
    """
    with warnings.catch_warnings():
        warnings.simplefilter('error', SaveLoadSkforecastWarning)
        save_forecaster(
            forecaster=forecaster, file_name=str(tmp_path / 'forecaster.joblib')
        )


def test_save_forecaster_ValueError_when_invalid_backend():
    """
    Test ValueError when an invalid backend is passed to save_forecaster.
    """
    forecaster = ForecasterRecursive(estimator=LinearRegression(), lags=3)
    err_msg = re.escape(
        "Invalid `backend` argument: 'invalid_backend'. "
        "Valid options are: 'cloudpickle', 'joblib', 'pickle', 'skops'."
    )
    with pytest.raises(ValueError, match=err_msg):
        save_forecaster(
            forecaster=forecaster,
            file_name='forecaster',
            backend='invalid_backend',
            verbose=False,
        )


@pytest.mark.parametrize(
    "file_name, backend, expected_file",
    [
        ('model', 'joblib', 'model.joblib'),
        ('model.joblib', 'joblib', 'model.joblib'),
        ('model.pkl', 'joblib', 'model.joblib'),
        ('model.PKL', 'pickle', 'model.pkl'),
        ('model_v1.2', 'joblib', 'model_v1.2.joblib'),
        ('forecaster_2026.10.04', 'pickle', 'forecaster_2026.10.04.pkl'),
        ('model.bin', 'joblib', 'model.bin.joblib'),
    ],
    ids=[
        'no extension',
        'same extension',
        'other backend extension',
        'uppercase extension',
        'dotted name',
        'dotted date',
        'unknown extension',
    ]
)
def test_save_forecaster_file_name_extension(
    file_name, backend, expected_file, tmp_path
):
    """
    Test that save_forecaster adds the backend extension to the file name and
    only replaces the extension when it is a backend extension, so the dots in
    the name are kept. The saved file loads with the inferred backend.
    """
    forecaster = ForecasterRecursive(estimator=LinearRegression(), lags=3)
    forecaster.fit(y=pd.Series(np.arange(20, dtype=float)))
    save_forecaster(
        forecaster=forecaster, file_name=str(tmp_path / file_name), backend=backend
    )
    forecaster_loaded = load_forecaster(
        file_name=str(tmp_path / expected_file), verbose=False
    )

    assert os.listdir(tmp_path) == [expected_file]
    np.testing.assert_array_equal(forecaster_loaded.lags, forecaster.lags)


def test_save_forecaster_replaces_file_saved_before(tmp_path):
    """
    Test that save_forecaster replaces a file saved before with the same name,
    without leaving the temporary file in the folder.
    """
    y = pd.Series(np.arange(20, dtype=float))
    file_name = str(tmp_path / "forecaster.joblib")
    for lags in [3, 5]:
        forecaster = ForecasterRecursive(estimator=LinearRegression(), lags=lags)
        forecaster.fit(y=y)
        save_forecaster(forecaster=forecaster, file_name=file_name)

    forecaster_loaded = load_forecaster(file_name=file_name, verbose=False)

    assert os.listdir(tmp_path) == ["forecaster.joblib"]
    np.testing.assert_array_equal(forecaster_loaded.lags, np.array([1, 2, 3, 4, 5]))


@pytest.mark.parametrize(
    "previous_file",
    [False, True],
    ids=lambda previous_file: f"previous_file: {previous_file}"
)
@pytest.mark.parametrize(
    "backend, file_name",
    [("joblib", "forecaster.joblib"), ("pickle", "forecaster.pkl")],
    ids=["joblib", "pickle"]
)
def test_save_forecaster_leaves_no_partial_file_when_saving_fails(
    backend, file_name, previous_file, tmp_path
):
    """
    Test that, when the forecaster cannot be serialized, save_forecaster
    raises the error and leaves neither a partial file nor the temporary file,
    and that a file saved before with the same name is kept.
    """
    y = pd.Series(np.arange(20, dtype=float))
    file_path = tmp_path / file_name
    if previous_file:
        forecaster = ForecasterRecursive(estimator=LinearRegression(), lags=3)
        forecaster.fit(y=y)
        save_forecaster(
            forecaster=forecaster, file_name=str(file_path), backend=backend
        )
        previous_content = file_path.read_bytes()

    forecaster = ForecasterRecursive(
        estimator=LinearRegression(), lags=3, weight_func=NotSerializableWeights()
    )
    forecaster.fit(y=y)
    err_msg = re.escape("cannot pickle 'NotSerializableWeights' object")
    with pytest.raises(TypeError, match=err_msg):
        save_forecaster(
            forecaster=forecaster, file_name=str(file_path), backend=backend
        )

    if previous_file:
        assert os.listdir(tmp_path) == [file_name]
        assert file_path.read_bytes() == previous_content
    else:
        assert os.listdir(tmp_path) == []


def test_save_forecaster_keeps_file_saved_before_when_replacing_it_fails(
    monkeypatch, tmp_path
):
    """
    Test that, when the temporary file cannot replace the file saved before
    (for example, on Windows, while another process has it open),
    save_forecaster raises the error, removes the temporary file and keeps
    the file saved before.
    """
    y = pd.Series(np.arange(20, dtype=float))
    file_path = tmp_path / "forecaster.joblib"
    forecaster = ForecasterRecursive(estimator=LinearRegression(), lags=3)
    forecaster.fit(y=y)
    save_forecaster(forecaster=forecaster, file_name=str(file_path))
    previous_content = file_path.read_bytes()

    def replace(src, dst):
        raise PermissionError("Access is denied")

    monkeypatch.setattr(save_load_module.os, "replace", replace)
    forecaster = ForecasterRecursive(estimator=LinearRegression(), lags=5)
    forecaster.fit(y=y)
    with pytest.raises(PermissionError, match="Access is denied"):
        save_forecaster(forecaster=forecaster, file_name=str(file_path))

    assert os.listdir(tmp_path) == ["forecaster.joblib"]
    assert file_path.read_bytes() == previous_content


def test_load_forecaster_ValueError_when_invalid_backend():
    """
    Test ValueError when an invalid backend is passed to load_forecaster.
    """
    err_msg = re.escape(
        "Invalid `backend` argument: 'invalid_backend'. "
        "Valid options are: 'cloudpickle', 'joblib', 'pickle', 'skops'."
    )
    with pytest.raises(ValueError, match=err_msg):
        load_forecaster(file_name='forecaster.joblib', backend='invalid_backend')


def test_load_forecaster_ValueError_when_unrecognized_extension():
    """
    Test ValueError when load_forecaster cannot infer the backend from an
    unrecognized file extension.
    """
    err_msg = re.escape(
        "Cannot infer backend from file extension '.xyz'. "
        "Recognized extensions: '.cloudpickle', '.joblib', '.pickle', '.pkl', "
        "'.skops'. Provide the `backend` argument explicitly."
    )
    with pytest.raises(ValueError, match=err_msg):
        load_forecaster(file_name='forecaster.xyz')


@pytest.mark.parametrize(
    "trusted",
    [True, False, ['skforecast.recursive._forecaster_recursive.ForecasterRecursive']],
    ids=lambda trusted: f'trusted: {trusted}'
)
@pytest.mark.parametrize(
    "file_name, backend, backend_text",
    [
        ('forecaster.joblib', None, "'joblib' (inferred from the file extension)"),
        ('forecaster.pkl', None, "'pickle' (inferred from the file extension)"),
        (
            'forecaster.cloudpickle', None,
            "'cloudpickle' (inferred from the file extension)"
        ),
        ('forecaster.skops', 'pickle', "'pickle'"),
    ],
    ids=['joblib', 'pickle', 'cloudpickle', 'pickle with .skops extension']
)
def test_load_forecaster_ValueError_when_trusted_and_backend_is_not_skops(
    file_name, backend, backend_text, trusted
):
    """
    Test ValueError when `trusted` is passed and the backend (explicit or
    inferred from the file extension) is not 'skops', since `trusted` has no
    effect with joblib, pickle or cloudpickle. The file is not read.
    """
    err_msg = re.escape(
        f"`trusted` is only used with backend='skops', but the backend of "
        f"'{file_name}' is {backend_text}. Loading a file saved with joblib, "
        f"pickle or cloudpickle runs code stored in the file, so only load it if "
        f"you trust its source. Remove the `trusted` argument, or load a file "
        f"saved with backend='skops'."
    )
    with pytest.raises(ValueError, match=err_msg):
        load_forecaster(file_name=file_name, backend=backend, trusted=trusted)


@pytest.mark.parametrize(
    "trusted, type_name",
    [
        ('skforecast.recursive._forecaster_recursive.ForecasterRecursive', 'str'),
        (('skforecast.recursive._forecaster_recursive.ForecasterRecursive',), 'tuple'),
        (['skforecast.recursive._forecaster_recursive.ForecasterRecursive', 1], 'list'),
    ],
    ids=['str', 'tuple', 'list with int']
)
def test_load_forecaster_TypeError_when_trusted_is_not_bool_or_list_of_str(
    trusted, type_name
):
    """
    Test TypeError when `trusted` is not a bool or a list of str. The file is
    not read.
    """
    err_msg = re.escape(
        f"`trusted` must be a bool or a list of str (type names). Got {type_name}."
    )
    with pytest.raises(TypeError, match=err_msg):
        load_forecaster(file_name='forecaster.skops', trusted=trusted)


@pytest.mark.parametrize(
    "backend",
    ['joblib', 'pickle', 'skops'],
    ids=lambda backend: f'backend: {backend}'
)
def test_load_forecaster_TypeError_when_file_does_not_contain_a_forecaster(
    backend, tmp_path
):
    """
    Test TypeError when the file does not contain a skforecast forecaster
    (here, a scikit-learn estimator), with every backend.
    """
    estimator = LinearRegression().fit(np.arange(10).reshape(-1, 1), np.arange(10))
    file_name = str(tmp_path / f'estimator.{backend}')
    if backend == 'joblib':
        joblib.dump(estimator, file_name)
    elif backend == 'pickle':
        with open(file_name, 'wb') as file:
            pickle.dump(estimator, file)
    else:
        skops.io.dump(estimator, file_name)

    err_msg = re.escape(
        f"'{file_name}' does not contain a skforecast forecaster. It contains an "
        f"object of type 'sklearn.linear_model._base.LinearRegression'."
    )
    with pytest.raises(TypeError, match=err_msg):
        load_forecaster(
            file_name = file_name,
            backend   = backend,
            trusted   = True if backend == 'skops' else None,
            verbose   = False
        )


@pytest.mark.parametrize(
    "backend",
    ['joblib', 'skops'],
    ids=lambda backend: f'backend: {backend}'
)
def test_load_forecaster_verbose_calls_summary_method_of_the_class(
    backend, tmp_path, capsys
):
    """
    Test that `load_forecaster(..., verbose=True)` prints the summary with the
    `summary` method of the forecaster class, not with an instance attribute
    of the loaded object with the same name.
    """
    forecaster = ForecasterRecursive(estimator=LinearRegression(), lags=3)
    forecaster.fit(y=pd.Series(np.arange(20, dtype=float)))
    forecaster.summary = summary_instance_attribute
    file_name = str(tmp_path / f'forecaster.{backend}')
    save_forecaster(
        forecaster=forecaster, file_name=file_name, backend=backend, verbose=False
    )
    capsys.readouterr()

    trusted = None
    if backend == 'skops':
        module = summary_instance_attribute.__module__
        trusted = [f"{module}.summary_instance_attribute"]
    forecaster_loaded = load_forecaster(
        file_name=file_name, backend=backend, trusted=trusted, verbose=True
    )

    assert forecaster_loaded.summary is summary_instance_attribute
    assert 'ForecasterRecursive' in capsys.readouterr().out


@pytest.mark.parametrize(
    "function",
    ['save_forecaster', 'load_forecaster'],
    ids=lambda function: f'function: {function}'
)
@pytest.mark.parametrize(
    "case",
    ['version lower than minimum', 'not installed'],
    ids=lambda case: f'skops {case}'
)
def test_save_load_forecaster_ImportError_when_skops_version_is_not_supported(
    case, function, tmp_path, monkeypatch
):
    """
    Test ImportError when backend='skops' is used and skops is not installed, or
    its version is lower than the minimum version supported (0.14), in
    `save_forecaster` and in `load_forecaster`.
    """
    forecaster = ForecasterRecursive(estimator=LinearRegression(), lags=3)
    forecaster.fit(y=pd.Series(np.arange(20, dtype=float)))
    file_name = str(tmp_path / 'forecaster.skops')
    if function == 'load_forecaster':
        save_forecaster(
            forecaster=forecaster, file_name=file_name, backend='skops', verbose=False
        )

    if case == 'not installed':
        monkeypatch.setitem(sys.modules, 'skops', None)
        monkeypatch.setitem(sys.modules, 'skops.io', None)
        err_msg = re.escape(
            "'skops' is required for backend='skops' but is not installed. "
            "Install it with: pip install \"skops>=0.14\""
        )
    else:
        monkeypatch.setattr(skops, '__version__', '0.13.0')
        err_msg = re.escape(
            "backend='skops' requires skops 0.14 or later, but version 0.13.0 is "
            "installed. Upgrade it with: pip install --upgrade \"skops>=0.14\""
        )

    with pytest.raises(ImportError, match=err_msg):
        if function == 'save_forecaster':
            save_forecaster(
                forecaster=forecaster, file_name=file_name, backend='skops',
                verbose=False
            )
        else:
            load_forecaster(file_name=file_name, trusted=True, verbose=False)


def test_load_forecaster_backend_auto_detection():
    """
    Test that load_forecaster correctly infers the backend from the file
    extension when `backend=None`.
    """
    forecaster = ForecasterRecursive(estimator=LinearRegression(), lags=3)
    rng = np.random.default_rng(123)
    y = pd.Series(rng.normal(size=100))
    forecaster.fit(y=y)

    backends = [
        ('joblib', '.joblib'),
        ('pickle', '.pkl'),
        ('cloudpickle', '.cloudpickle'),
        ('skops', '.skops'),
    ]
    for backend, extension in backends:
        save_forecaster(
            forecaster=forecaster,
            file_name='forecaster_autodetect',
            backend=backend,
            verbose=False,
        )
        file_path = 'forecaster_autodetect' + extension
        forecaster_loaded = load_forecaster(
            file_name = file_path,
            backend   = None,
            trusted   = True if backend == 'skops' else None,
            verbose   = False
        )
        os.remove(file_path)
        assert forecaster_loaded.skforecast_version == forecaster.skforecast_version


def _assert_attribute_equal(a, b):
    """
    Recursively assert that two forecaster attributes are equal, dispatching on
    type (numpy ndarray, pandas Series, DataFrame, Index, dict, or scalar).
    """
    if isinstance(a, np.ndarray):
        np.testing.assert_array_almost_equal(a, b)
    elif isinstance(a, pd.Series):
        pd.testing.assert_series_equal(a, b)
    elif isinstance(a, pd.DataFrame):
        pd.testing.assert_frame_equal(a, b)
    elif isinstance(a, pd.Index):
        pd.testing.assert_index_equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a.keys():
            _assert_attribute_equal(a[k], b[k])
    else:
        assert a == b


def _build_fitted_forecaster_recursive():
    """
    Build and fit a ForecasterRecursive (DataFrame `last_window_`, Index
    `training_range_`).
    """
    forecaster = ForecasterRecursive(
        estimator=LinearRegression(), lags=3, transformer_y=StandardScaler()
    )
    rng = np.random.default_rng(12345)
    y = pd.Series(rng.normal(size=100))
    forecaster.fit(y=y)

    return forecaster


def _build_fitted_forecaster_recursive_datetime():
    """
    Build and fit a ForecasterRecursive on a DatetimeIndex series (DataFrame
    `last_window_` with a DatetimeIndex, DatetimeIndex `training_range_`).
    """
    forecaster = ForecasterRecursive(
        estimator=LinearRegression(), lags=3, transformer_y=StandardScaler()
    )
    rng = np.random.default_rng(12345)
    idx = pd.date_range('2020-01-01', periods=100, freq='D')
    y = pd.Series(rng.normal(size=100), index=idx)
    forecaster.fit(y=y)

    return forecaster


def _build_fitted_forecaster_multiseries():
    """
    Build and fit a ForecasterRecursiveMultiSeries (dict `last_window_`, dict
    `training_range_`).
    """
    forecaster = ForecasterRecursiveMultiSeries(
        estimator=LinearRegression(), lags=3, transformer_series=StandardScaler()
    )
    rng = np.random.default_rng(12345)
    series = pd.DataFrame(
        {'serie_1': rng.normal(size=100), 'serie_2': rng.normal(size=100)}
    )
    forecaster.fit(series=series)

    return forecaster


def _build_fitted_forecaster_stats():
    """
    Build and fit a ForecasterStats (Series `last_window_`, DatetimeIndex
    `training_range_`).
    """
    forecaster = ForecasterStats(estimator=Arima(order=(1, 0, 0)))
    rng = np.random.default_rng(12345)
    idx = pd.date_range('2020-01-01', periods=60, freq='MS')
    y = pd.Series(rng.normal(size=60), index=idx)
    forecaster.fit(y=y)

    return forecaster


def _build_fitted_forecaster_direct():
    """
    Build and fit a ForecasterDirect (DataFrame `last_window_`, Index
    `training_range_`).
    """
    forecaster = ForecasterDirect(
        estimator=LinearRegression(), steps=5, lags=3, transformer_y=StandardScaler()
    )
    rng = np.random.default_rng(12345)
    y = pd.Series(rng.normal(size=100))
    forecaster.fit(y=y)

    return forecaster


def _build_fitted_forecaster_direct_multivariate():
    """
    Build and fit a ForecasterDirectMultiVariate (DataFrame `last_window_`,
    Index `training_range_`).
    """
    forecaster = ForecasterDirectMultiVariate(
        estimator=LinearRegression(),
        level='serie_1',
        steps=5,
        lags=3,
        transformer_series=StandardScaler(),
    )
    rng = np.random.default_rng(12345)
    series = pd.DataFrame(
        {'serie_1': rng.normal(size=100), 'serie_2': rng.normal(size=100)}
    )
    forecaster.fit(series=series)

    return forecaster


def _build_fitted_forecaster_classifier():
    """
    Build and fit a ForecasterRecursiveClassifier (DataFrame `last_window_`,
    Index `training_range_`).
    """
    forecaster = ForecasterRecursiveClassifier(estimator=LogisticRegression(), lags=3)
    rng = np.random.default_rng(12345)
    y = pd.Series(rng.choice(['a', 'b', 'c'], size=100))
    forecaster.fit(y=y)

    return forecaster


@pytest.mark.parametrize(
    "build_forecaster",
    [
        _build_fitted_forecaster_recursive,
        _build_fitted_forecaster_multiseries,
        _build_fitted_forecaster_stats,
    ],
    ids=['ForecasterRecursive', 'ForecasterRecursiveMultiSeries', 'ForecasterStats']
)
@pytest.mark.parametrize(
    "backend, extension",
    [('pickle', '.pkl'), ('cloudpickle', '.cloudpickle')],
    ids=['pickle', 'cloudpickle']
)
def test_save_and_load_forecaster_round_trip(backend, extension, build_forecaster):
    """
    Test that forecasters of different types round-trip through the pickle and
    cloudpickle backends. Covers the `last_window_` shapes (DataFrame for single
    series, dict for multi-series, Series for ForecasterStats) and the
    `training_range_` shapes (Index and dict of Index), plus functional
    equivalence of the predictions. Deep attribute equality for the default
    joblib backend is covered by `test_save_and_load_forecaster_persistence`.
    """
    forecaster = build_forecaster()
    predictions = forecaster.predict(steps=5)

    file_base = f'forecaster_round_trip_{backend}_{type(forecaster).__name__}'
    save_forecaster(
        forecaster=forecaster, file_name=file_base, backend=backend, verbose=False
    )
    expected_file = file_base + extension
    assert os.path.exists(expected_file)

    forecaster_loaded = load_forecaster(
        file_name=expected_file, backend=backend, verbose=False
    )
    os.remove(expected_file)

    # Functional equivalence: the loaded forecaster predicts identically.
    _assert_attribute_equal(predictions, forecaster_loaded.predict(steps=5))
    # Shape-bearing attributes (`last_window_`, `training_range_`).
    _assert_attribute_equal(forecaster.last_window_, forecaster_loaded.last_window_)
    _assert_attribute_equal(forecaster.training_range_, forecaster_loaded.training_range_)


@pytest.mark.parametrize("weight_func",
                         [custom_weights,
                          {'serie_1': custom_weights, 'serie_2': custom_weights2}],
                         ids=lambda func: f'weight_func: {type(func)}')
def test_save_forecaster_cloudpickle_no_py_file_for_weight_func(weight_func):
    """
    Test that cloudpickle embeds custom weight functions in the file and does
    not create separate .py files nor raise a SaveLoadSkforecastWarning.
    """
    series = pd.DataFrame(
        {'serie_1': np.random.normal(size=20),
         'serie_2': np.random.normal(size=20)}
    ).to_dict(orient='series')

    forecaster = ForecasterRecursiveMultiSeries(
                     estimator          = LinearRegression(),
                     lags               = 5,
                     weight_func        = weight_func,
                     transformer_series = StandardScaler()
                 )
    forecaster.fit(series=series)

    with warnings.catch_warnings():
        warnings.simplefilter('error', SaveLoadSkforecastWarning)
        save_forecaster(
            forecaster=forecaster,
            file_name='forecaster_cloudpickle_wf',
            backend='cloudpickle',
            save_custom_functions=False,
            verbose=False,
        )

    expected_file = 'forecaster_cloudpickle_wf.cloudpickle'
    assert os.path.exists(expected_file)
    os.remove(expected_file)

    weight_functions = weight_func.values() if isinstance(weight_func, dict) else [weight_func]
    for func in weight_functions:
        py_file = func.__name__ + '.py'
        assert not os.path.exists(py_file)


def test_save_forecaster_cloudpickle_no_warning_for_window_features():
    """
    Test that cloudpickle does not raise SaveLoadSkforecastWarning for custom
    user-defined window features classes.
    """
    window_features = UserWindowFeature(
        window_sizes=[1, 2], features_names=['feature_1', 'feature_2']
    )
    forecaster = ForecasterRecursiveMultiSeries(
                     estimator       = LinearRegression(),
                     lags            = 5,
                     window_features = window_features
                 )

    with warnings.catch_warnings():
        warnings.simplefilter('error', SaveLoadSkforecastWarning)
        save_forecaster(
            forecaster=forecaster,
            file_name='forecaster_cloudpickle_wf2',
            backend='cloudpickle',
            verbose=False,
        )

    expected_file = 'forecaster_cloudpickle_wf2.cloudpickle'
    assert os.path.exists(expected_file)
    os.remove(expected_file)


def test_save_and_load_forecaster_cloudpickle_embeds_local_weight_func():
    """
    Test that cloudpickle embeds by value a custom weight function defined in a
    local scope (not importable by reference), so the loaded forecaster stays
    functional. The pickle backend cannot serialize such a function.
    """
    def local_weights(index):
        return np.ones(len(index))

    forecaster = ForecasterRecursive(
        estimator=LinearRegression(), lags=3, weight_func=local_weights
    )
    rng = np.random.default_rng(12345)
    y = pd.Series(rng.normal(size=50))
    forecaster.fit(y=y)
    predictions_before = forecaster.predict(steps=5)

    # The pickle backend cannot serialize a locally-defined function
    with pytest.raises((pickle.PicklingError, AttributeError)):
        save_forecaster(
            forecaster=forecaster,
            file_name='forecaster_local_wf',
            backend='pickle',
            verbose=False,
        )
    if os.path.exists('forecaster_local_wf.pkl'):
        os.remove('forecaster_local_wf.pkl')

    # cloudpickle embeds the function by value
    save_forecaster(
        forecaster=forecaster,
        file_name='forecaster_local_wf',
        backend='cloudpickle',
        verbose=False,
    )
    forecaster_loaded = load_forecaster(
        file_name='forecaster_local_wf.cloudpickle', verbose=False
    )
    os.remove('forecaster_local_wf.cloudpickle')

    assert callable(forecaster_loaded.weight_func)
    np.testing.assert_array_equal(
        forecaster_loaded.weight_func(y.index), np.ones(len(y))
    )
    pd.testing.assert_series_equal(
        predictions_before, forecaster_loaded.predict(steps=5)
    )


@pytest.mark.parametrize(
    "build_forecaster",
    [
        _build_fitted_forecaster_recursive,
        _build_fitted_forecaster_recursive_datetime,
        _build_fitted_forecaster_multiseries,
        _build_fitted_forecaster_direct,
        _build_fitted_forecaster_direct_multivariate,
        _build_fitted_forecaster_classifier,
    ],
    ids=[
        'ForecasterRecursive',
        'ForecasterRecursive_datetime',
        'ForecasterRecursiveMultiSeries',
        'ForecasterDirect',
        'ForecasterDirectMultiVariate',
        'ForecasterRecursiveClassifier',
    ]
)
def test_save_and_load_forecaster_round_trip_skops(build_forecaster):
    """
    Test that forecasters with a scikit-learn estimator round-trip through the
    skops backend. Covers the `last_window_`/`training_range_` shapes (DataFrame
    and Index for single series, dict of each for multi-series) that skops must
    decompose and reconstruct, functional equivalence of the predictions, and
    that `save_forecaster` does not mutate the in-memory forecaster.
    """
    forecaster = build_forecaster()
    predictions = forecaster.predict(steps=5)
    last_window_before = forecaster.last_window_
    training_range_before = forecaster.training_range_

    file_base = f'forecaster_round_trip_skops_{type(forecaster).__name__}'
    save_forecaster(
        forecaster=forecaster, file_name=file_base, backend='skops', verbose=False
    )
    expected_file = file_base + '.skops'
    assert os.path.exists(expected_file)

    # save_forecaster must not mutate the in-memory forecaster: skops
    # serializes a decomposed copy.
    assert forecaster.last_window_ is last_window_before
    assert forecaster.training_range_ is training_range_before

    forecaster_loaded = load_forecaster(
        file_name=expected_file, backend='skops', trusted=True, verbose=False
    )
    os.remove(expected_file)

    # Functional equivalence: the loaded forecaster predicts identically.
    _assert_attribute_equal(predictions, forecaster_loaded.predict(steps=5))
    # Shape-bearing attributes that the skops backend reconstructs.
    _assert_attribute_equal(forecaster.last_window_, forecaster_loaded.last_window_)
    _assert_attribute_equal(forecaster.training_range_, forecaster_loaded.training_range_)


@pytest.mark.parametrize(
    "forecaster, index",
    [
        (
            ForecasterRecursive(
                estimator=LinearRegression(),
                lags=3,
                window_features=RollingFeatures(stats=['mean', 'std'], window_sizes=4),
            ),
            pd.date_range('2020-01-01', periods=100, freq='D'),
        ),
        (
            ForecasterRecursive(
                estimator=LinearRegression(),
                lags=3,
                window_features=RollingFeatures(stats=['mean', 'std'], window_sizes=4),
            ),
            pd.RangeIndex(100),
        ),
        (
            ForecasterDirect(
                estimator=LinearRegression(),
                steps=5,
                lags=3,
                window_features=RollingFeatures(stats=['mean', 'std'], window_sizes=4),
            ),
            pd.date_range('2020-01-01', periods=100, freq='D'),
        ),
        (
            ForecasterRecursiveMultiSeries(
                estimator=LinearRegression(),
                lags=3,
                window_features=RollingFeatures(stats=['mean', 'std'], window_sizes=4),
            ),
            pd.date_range('2020-01-01', periods=100, freq='D'),
        ),
        (
            ForecasterDirectMultiVariate(
                estimator=LinearRegression(),
                level='serie_1',
                steps=5,
                lags=3,
                window_features=RollingFeatures(stats=['mean', 'std'], window_sizes=4),
            ),
            pd.date_range('2020-01-01', periods=100, freq='D'),
        ),
        (
            ForecasterRecursiveClassifier(
                estimator=LogisticRegression(),
                lags=3,
                window_features=RollingFeaturesClassification(
                    stats=['proportion', 'mode'], window_sizes=4
                ),
            ),
            pd.date_range('2020-01-01', periods=100, freq='D'),
        ),
    ],
    ids=[
        'ForecasterRecursive',
        'ForecasterRecursive_RangeIndex',
        'ForecasterDirect',
        'ForecasterRecursiveMultiSeries',
        'ForecasterDirectMultiVariate',
        'ForecasterRecursiveClassifier',
    ]
)
def test_save_and_load_forecaster_round_trip_skops_window_features(
    forecaster, index, tmp_path
):
    """
    Test that forecasters with window features round-trip through the skops
    backend. The window features must not keep the pandas Rolling objects of
    the training series, which skops cannot serialize.
    """
    rng = np.random.default_rng(12345)
    if isinstance(forecaster, ForecasterRecursiveClassifier):
        y = pd.Series(rng.choice(['a', 'b', 'c'], size=100), index=index)
        forecaster.fit(y=y)
    elif isinstance(
        forecaster, (ForecasterRecursiveMultiSeries, ForecasterDirectMultiVariate)
    ):
        series = pd.DataFrame(
            {'serie_1': rng.normal(size=100), 'serie_2': rng.normal(size=100)},
            index=index,
        )
        forecaster.fit(series=series)
    else:
        y = pd.Series(rng.normal(size=100), index=index)
        forecaster.fit(y=y)
    predictions = forecaster.predict(steps=5)

    file_name = str(tmp_path / 'forecaster.skops')
    save_forecaster(
        forecaster=forecaster, file_name=file_name, backend='skops', verbose=False
    )
    forecaster_loaded = load_forecaster(
        file_name=file_name, backend='skops', trusted=True, verbose=False
    )

    _assert_attribute_equal(predictions, forecaster_loaded.predict(steps=5))


@pytest.mark.parametrize(
    "index",
    [
        pd.date_range('2024-03-25', periods=200, freq='h', tz='Europe/Madrid'),
        pd.date_range('2024-03-25', periods=140, freq='h', tz='Europe/Madrid'),
        pd.date_range(
            '2024-02-01', periods=30, freq='D', tz=zoneinfo.ZoneInfo('America/New_York')
        ),
        pd.date_range('2024-01-01', periods=100, freq='500ms'),
        pd.date_range(
            '2024-11-01',
            periods=36,
            freq=pd.offsets.CustomBusinessDay(holidays=['2024-12-25']),
        ),
    ],
    ids=[
        'dst_change_in_training',
        'dst_change_in_predictions',
        'zoneinfo_dst_change_in_predictions',
        'freq_500ms',
        'custom_business_day_with_holidays',
    ]
)
def test_save_and_load_forecaster_round_trip_skops_datetime_index(index, tmp_path):
    """
    Test that a forecaster trained on a DatetimeIndex round-trips through the
    skops backend and predicts the same values with the same index (time zone,
    daylight saving time changes and frequency).
    """
    rng = np.random.default_rng(12345)
    y = pd.Series(rng.normal(size=len(index)), index=index)
    forecaster = ForecasterRecursive(estimator=LinearRegression(), lags=3)
    forecaster.fit(y=y)
    predictions = forecaster.predict(steps=15)

    file_name = str(tmp_path / 'forecaster.skops')
    save_forecaster(
        forecaster=forecaster, file_name=file_name, backend='skops', verbose=False
    )
    forecaster_loaded = load_forecaster(
        file_name=file_name, backend='skops', trusted=True, verbose=False
    )

    pd.testing.assert_series_equal(predictions, forecaster_loaded.predict(steps=15))


@pytest.mark.parametrize(
    "exog_type",
    ['categorical', 'pyarrow'],
    ids=lambda exog_type: f'exog: {exog_type}'
)
@pytest.mark.parametrize(
    "forecaster_class",
    [ForecasterRecursive, ForecasterRecursiveMultiSeries],
    ids=lambda forecaster_class: forecaster_class.__name__
)
def test_save_and_load_forecaster_round_trip_skops_exog_dtypes(
    forecaster_class, exog_type, tmp_path
):
    """
    Test that a forecaster trained with categorical exog (categories of int32
    and str, all of them seen in training) or pyarrow exog round-trips through
    the skops backend, keeps the same exog dtypes and predicts the same values.
    """
    rng = np.random.default_rng(12345)
    index = pd.date_range('2020-01-01', periods=65, freq='D')
    if exog_type == 'categorical':
        exog = pd.DataFrame(
            {
                'day_of_week': pd.Categorical(index.day_of_week),
                'day_name': pd.Categorical(index.day_name()),
            },
            index=index,
        )
    else:
        exog = pd.DataFrame(
            {'exog_1': rng.normal(size=65)}, index=index, dtype='double[pyarrow]'
        )
    exog_train = exog.iloc[:60]
    exog_predict = exog.iloc[60:]
    y = pd.Series(rng.normal(size=60), index=index[:60])

    forecaster = forecaster_class(estimator=LinearRegression(), lags=3)
    if isinstance(forecaster, ForecasterRecursiveMultiSeries):
        series = {'serie_1': y, 'serie_2': y * 2}
        forecaster.fit(
            series=series, exog={'serie_1': exog_train, 'serie_2': exog_train}
        )
        exog_predict = {'serie_1': exog_predict, 'serie_2': exog_predict}
    else:
        forecaster.fit(y=y, exog=exog_train)
    predictions = forecaster.predict(steps=5, exog=exog_predict)

    file_name = str(tmp_path / 'forecaster.skops')
    save_forecaster(
        forecaster=forecaster, file_name=file_name, backend='skops', verbose=False
    )
    forecaster_loaded = load_forecaster(
        file_name=file_name, backend='skops', trusted=True, verbose=False
    )

    assert not predictions.isna().to_numpy().any()
    assert forecaster_loaded.exog_dtypes_in_ == forecaster.exog_dtypes_in_
    assert forecaster_loaded.exog_dtypes_out_ == forecaster.exog_dtypes_out_
    _assert_attribute_equal(
        predictions, forecaster_loaded.predict(steps=5, exog=exog_predict)
    )


@pytest.mark.parametrize(
    "forecaster, index",
    [
        (
            ForecasterEquivalentDate(offset=pd.DateOffset(days=7), n_offsets=2),
            pd.date_range('2020-01-01', periods=60, freq='D'),
        ),
        (
            ForecasterRecursive(estimator=LinearRegression(), lags=3),
            pd.date_range('2020-01-31', periods=48, freq=pd.DateOffset(months=1)),
        ),
    ],
    ids=['ForecasterEquivalentDate_offset', 'ForecasterRecursive_freq']
)
def test_save_and_load_forecaster_round_trip_skops_DateOffset(
    forecaster, index, tmp_path
):
    """
    Test that a forecaster with a generic pandas DateOffset (the `offset` of
    ForecasterEquivalentDate, and its `window_size` before fitting, or the
    frequency of the series) round-trips through the skops backend, before
    and after fitting, and predicts the same values.
    """
    file_name = str(tmp_path / 'forecaster.skops')
    save_forecaster(
        forecaster=forecaster, file_name=file_name, backend='skops', verbose=False
    )
    forecaster_loaded = load_forecaster(
        file_name=file_name, backend='skops', trusted=True, verbose=False
    )

    assert forecaster_loaded.window_size == forecaster.window_size

    rng = np.random.default_rng(12345)
    y = pd.Series(rng.normal(size=len(index)), index=index)
    forecaster.fit(y=y)
    predictions = forecaster.predict(steps=5)
    save_forecaster(
        forecaster=forecaster, file_name=file_name, backend='skops', verbose=False
    )
    forecaster_loaded = load_forecaster(
        file_name=file_name, backend='skops', trusted=True, verbose=False
    )

    pd.testing.assert_series_equal(predictions, forecaster_loaded.predict(steps=5))


@pytest.mark.parametrize(
    "trusted",
    [None, False],
    ids=lambda trusted: f'trusted: {trusted}'
)
def test_load_forecaster_skops_raises_when_untrusted_by_default(trusted):
    """
    Test that load_forecaster with backend='skops' and the default
    `trusted=None` (or `False`) raises UntrustedTypesFoundException, listing
    the untrusted types and pointing to `trusted=True`, instead of trusting
    any type of the file.
    """

    forecaster = _build_fitted_forecaster_recursive()
    file_base = 'forecaster_skops_untrusted'
    save_forecaster(
        forecaster=forecaster, file_name=file_base, backend='skops', verbose=False
    )
    expected_file = file_base + '.skops'

    err_msg = re.escape(
        "skops does not load these types unless you trust them. Use "
        "`trusted=True` to trust the types of a skforecast forecaster: "
        "skforecast, pandas and numpy types, and the estimators of "
        "scikit-learn, LightGBM, XGBoost and CatBoost."
    )
    with pytest.raises(UntrustedTypesFoundException, match=err_msg) as excinfo:
        load_forecaster(
            file_name=expected_file, backend='skops', trusted=trusted, verbose=False
        )
    os.remove(expected_file)

    # The skops-generated part of the message lists the actual untrusted types,
    # and there are no other types than those of a skforecast forecaster.
    assert 'ForecasterRecursive' in str(excinfo.value)
    assert 'The file also contains other types' not in str(excinfo.value)


def test_load_forecaster_skops_trusted_list():
    """
    Test that load_forecaster with backend='skops' loads the forecaster when the
    untrusted types are passed explicitly as a list to `trusted`, and that the
    loaded forecaster predicts identically.
    """

    forecaster = _build_fitted_forecaster_recursive()
    predictions = forecaster.predict(steps=5)
    file_base = 'forecaster_skops_trusted_list'
    save_forecaster(
        forecaster=forecaster, file_name=file_base, backend='skops', verbose=False
    )
    expected_file = file_base + '.skops'

    trusted = skops.io.get_untrusted_types(file=expected_file)
    forecaster_loaded = load_forecaster(
        file_name=expected_file, backend='skops', trusted=trusted, verbose=False
    )
    os.remove(expected_file)

    _assert_attribute_equal(predictions, forecaster_loaded.predict(steps=5))


@pytest.mark.parametrize(
    "forecaster, exog_dtype",
    [
        (
            ForecasterRecursive(
                estimator=RandomForestRegressor(
                    n_estimators=2, max_depth=2, random_state=123
                ),
                lags=3,
            ),
            None,
        ),
        (
            ForecasterRecursive(
                estimator=HistGradientBoostingRegressor(max_iter=5, random_state=123),
                lags=3,
            ),
            None,
        ),
        (
            ForecasterRecursive(
                estimator=LGBMRegressor(n_estimators=5, verbose=-1, random_state=123),
                lags=3,
            ),
            'Int64',
        ),
        (
            ForecasterDirect(
                estimator=XGBRegressor(n_estimators=5, random_state=123),
                steps=5,
                lags=3,
            ),
            'boolean',
        ),
        (
            ForecasterRecursiveMultiSeries(
                estimator=CatBoostRegressor(
                    iterations=5, verbose=0, random_seed=123, allow_writing_files=False
                ),
                lags=3,
            ),
            'Float64',
        ),
        (
            ForecasterRecursive(
                estimator=HistGradientBoostingRegressor(
                    max_iter=5, categorical_features='from_dtype', random_state=123
                ),
                lags=3,
            ),
            'category',
        ),
        (
            ForecasterRecursive(
                estimator=HistGradientBoostingRegressor(
                    max_iter=5, categorical_features='from_dtype', random_state=123
                ),
                lags=3,
            ),
            'interval',
        ),
        (
            ForecasterRecursive(
                estimator=LinearRegression(),
                lags=3,
                transformer_exog=make_column_transformer(
                    (OneHotEncoder(sparse_output=False), ['exog']),
                    verbose_feature_names_out=False,
                ).set_output(transform='pandas'),
            ),
            'string',
        ),
        (
            ForecasterRecursive(
                estimator=LinearRegression(),
                lags=3,
                transformer_exog=make_column_transformer(
                    (OneHotEncoder(sparse_output=False), ['exog']),
                    verbose_feature_names_out=False,
                ).set_output(transform='pandas'),
            ),
            str,
        ),
        (
            ForecasterRecursive(
                estimator=StackingRegressor(
                    estimators=[('lr', LinearRegression())],
                    final_estimator=LinearRegression(),
                ),
                lags=3,
            ),
            None,
        ),
        (
            ForecasterRecursive(
                estimator=make_pipeline(
                    SplineTransformer(n_knots=3),
                    SelectKBest(f_regression, k=2),
                    LinearRegression(),
                ),
                lags=3,
            ),
            None,
        ),
        (
            ForecasterEquivalentDate(offset=7, n_offsets=2, agg_func=np.median),
            None,
        ),
        (
            ForecasterEquivalentDate(offset=7, n_offsets=2, agg_func=np.amax),
            None,
        ),
    ],
    ids=[
        'RandomForestRegressor',
        'HistGradientBoostingRegressor',
        'LGBMRegressor, exog Int64',
        'XGBRegressor, exog boolean',
        'CatBoostRegressor, multiseries, exog dict Float64',
        'HistGradientBoostingRegressor, exog category',
        'HistGradientBoostingRegressor, exog category of intervals',
        'OneHotEncoder, exog string',
        'OneHotEncoder, exog str',
        'StackingRegressor',
        'SplineTransformer and SelectKBest',
        'ForecasterEquivalentDate, agg_func median',
        'ForecasterEquivalentDate, agg_func amax',
    ]
)
def test_load_forecaster_skops_trusted_True_loads_types_of_a_forecaster(
    forecaster, exog_dtype, tmp_path
):
    """
    Test that `trusted=True` loads forecasters whose types are not trusted by
    skops by default but are types of a skforecast forecaster: estimators of
    scikit-learn (trees, categorical features, ensembles, splines and feature
    selection), LightGBM, XGBoost and CatBoost, nullable, text and categorical
    (also of intervals) pandas dtypes of the exogenous variables, a dict of
    exogenous variables, and numpy aggregation functions. The loaded forecaster
    predicts the same values.
    """
    rng = np.random.default_rng(12345)
    index = pd.date_range('2020-01-01', periods=65, freq='D')
    y = pd.Series(rng.normal(size=60), index=index[:60], name='y')
    exog = exog_predict = None
    if exog_dtype is not None:
        values = rng.integers(0, 2, size=65)
        if exog_dtype == 'interval':
            exog = pd.DataFrame(
                {'exog': pd.cut(values, bins=[-1, 0.5, 2])}, index=index
            )
        else:
            exog = pd.DataFrame({'exog': values}, index=index).astype(exog_dtype)
        exog, exog_predict = exog.iloc[:60], exog.iloc[60:]

    if isinstance(forecaster, ForecasterRecursiveMultiSeries):
        forecaster.fit(
            series={'serie_1': y, 'serie_2': y * 2},
            exog={'serie_1': exog, 'serie_2': exog},
        )
        exog_predict = {'serie_1': exog_predict, 'serie_2': exog_predict}
    elif isinstance(forecaster, ForecasterEquivalentDate):
        forecaster.fit(y=y)
    else:
        forecaster.fit(y=y, exog=exog)
    predictions = forecaster.predict(steps=5, exog=exog_predict)

    file_name = str(tmp_path / 'forecaster.skops')
    save_forecaster(
        forecaster=forecaster, file_name=file_name, backend='skops', verbose=False
    )
    forecaster_loaded = load_forecaster(
        file_name=file_name, backend='skops', trusted=True, verbose=False
    )

    _assert_attribute_equal(
        predictions, forecaster_loaded.predict(steps=5, exog=exog_predict)
    )


@pytest.mark.parametrize(
    "dtype",
    [
        pytest.param(
            pd.StringDtype(na_value=pd.NA),
            marks=pytest.mark.skipif(
                PANDAS_GE_3, reason="Since pandas 3, skops cannot load `pd.NA`."
            ),
        ),
        pd.StringDtype(na_value=np.nan),
    ],
    ids=['na_value NA', 'na_value nan']
)
def test_load_forecaster_skops_trusted_True_loads_string_dtype_of_previous_versions(
    dtype, tmp_path, monkeypatch
):
    """
    Test that `trusted=True` loads a file that stores the text dtype of the
    exogenous variables as a pandas `StringDtype`, as previous versions of
    `save_forecaster` did (it is now decomposed into a plain dict).
    """
    decompose_dtype = save_load_module._decompose_dtype

    def decompose_dtype_previous_versions(dtype):
        if isinstance(dtype, pd.StringDtype):
            return dtype
        return decompose_dtype(dtype)

    monkeypatch.setattr(
        save_load_module, '_decompose_dtype', decompose_dtype_previous_versions
    )
    index = pd.date_range('2020-01-01', periods=60, freq='D')
    y = pd.Series(np.arange(60, dtype=float), index=index, name='y')
    exog = pd.DataFrame({'exog': np.arange(60) % 2}, index=index).astype(dtype)
    forecaster = ForecasterRecursive(
        estimator=LinearRegression(),
        lags=3,
        transformer_exog=make_column_transformer(
            (OneHotEncoder(sparse_output=False), ['exog']),
            verbose_feature_names_out=False,
        ).set_output(transform='pandas'),
    )
    forecaster.fit(y=y, exog=exog)
    file_name = str(tmp_path / 'forecaster.skops')
    save_forecaster(
        forecaster=forecaster, file_name=file_name, backend='skops', verbose=False
    )
    assert any(
        type_name.endswith('StringDtype')
        for type_name in skops.io.get_untrusted_types(file=file_name)
    )

    forecaster_loaded = load_forecaster(
        file_name=file_name, backend='skops', trusted=True, verbose=False
    )

    assert forecaster_loaded.exog_dtypes_in_ == {'exog': dtype}


def test_load_forecaster_skops_UntrustedTypesFoundException_when_custom_function_not_in_trusted(
    tmp_path
):
    """
    Test that a custom function (here, the `weight_func`) is not trusted by
    `trusted=True`: loading raises UntrustedTypesFoundException listing only
    that function, and the forecaster loads when its name is passed in a list,
    which is trusted in addition to the types of a skforecast forecaster. With
    the default `trusted=None`, the message lists it as a type that
    `trusted=True` does not trust.
    """
    rng = np.random.default_rng(12345)
    y = pd.Series(rng.normal(size=50), name='y')
    forecaster = ForecasterRecursive(
                     estimator   = LinearRegression(),
                     lags        = 3,
                     weight_func = custom_weights
                 )
    forecaster.fit(y=y)
    predictions = forecaster.predict(steps=5)
    file_name = str(tmp_path / 'forecaster.skops')
    save_forecaster(
        forecaster=forecaster, file_name=file_name, backend='skops', verbose=False
    )
    function_name = f"{custom_weights.__module__}.custom_weights"

    with pytest.raises(UntrustedTypesFoundException) as excinfo:
        load_forecaster(file_name=file_name, verbose=False)
    assert (
        f"The file also contains other types, which `trusted=True` does not "
        f"trust: ['{function_name}']. Review them and, only if you trust them, "
        f"pass them in a list: `trusted=[...]`."
    ) in str(excinfo.value)

    err_msg = re.escape(
        "These types are not types of a skforecast forecaster (e.g. custom "
        "functions or classes, or estimators of other libraries). Review them "
        "and, only if you trust them, pass them in a list: `trusted=[...]`. A "
        "trusted function or class can run code when the forecaster is loaded "
        "or used."
    )
    with pytest.raises(UntrustedTypesFoundException, match=err_msg) as excinfo:
        load_forecaster(file_name=file_name, trusted=True, verbose=False)
    assert (
        f"Untrusted types found in the file: ['{function_name}']"
    ) in str(excinfo.value)

    forecaster_loaded = load_forecaster(
        file_name=file_name, trusted=[function_name], verbose=False
    )
    assert forecaster_loaded.weight_func is custom_weights
    pd.testing.assert_series_equal(predictions, forecaster_loaded.predict(steps=5))


def _replace_type_in_skops_file(
    file_name, loader, old_module, module, name, new_loader=None
):
    """
    Replace, in the `schema.json` of a skops file, the module and name of the
    first node built by `loader` whose module is `old_module`, and its loader
    if `new_loader` is given.
    """
    with zipfile.ZipFile(file_name) as file:
        members = {info.filename: file.read(info.filename) for info in file.infolist()}
    schema = json.loads(members['schema.json'])
    nodes = [schema]
    while nodes:
        node = nodes.pop()
        if isinstance(node, dict):
            if (
                node.get('__loader__') == loader
                and node.get('__module__') == old_module
            ):
                node['__module__'] = module
                node['__class__'] = name
                if new_loader is not None:
                    node['__loader__'] = new_loader
                break
            nodes.extend(node.values())
        elif isinstance(node, list):
            nodes.extend(node)
    members['schema.json'] = json.dumps(schema).encode('utf-8')
    with zipfile.ZipFile(file_name, 'w') as file:
        for member, content in members.items():
            file.writestr(member, content)


def _replace_offset_in_skops_file(file_name, module, name, new_loader=None):
    """
    Replace, in the `schema.json` of a skops file, the module and name of the
    first pandas offset, which skops builds by calling its class with the
    arguments stored in the file, and its loader if `new_loader` is given.
    """
    _replace_type_in_skops_file(
        file_name, loader='ConstructorFromReduceNode',
        old_module='pandas._libs.tslibs.offsets', module=module, name=name,
        new_loader=new_loader
    )


def test_load_forecaster_skops_trusted_True_does_not_trust_class_imported_by_a_module(
    tmp_path
):
    """
    Test that `trusted=True` does not trust a class named in a skops file with
    a module of skforecast that imports it but does not define it (here,
    `pathlib.Path` imported in `skforecast.utils._save_load`): loading raises
    UntrustedTypesFoundException listing it.
    """
    forecaster = ForecasterRecursive(estimator=LinearRegression(), lags=3)
    y = pd.Series(
        np.arange(20, dtype=float),
        index=pd.date_range('2020-01-01', periods=20, freq='D')
    )
    forecaster.fit(y=y)
    file_name = str(tmp_path / 'forecaster.skops')
    save_forecaster(
        forecaster=forecaster, file_name=file_name, backend='skops', verbose=False
    )
    _replace_type_in_skops_file(
        file_name, loader='ObjectNode',
        old_module='skforecast.preprocessing._preprocessing',
        module='skforecast.utils._save_load', name='Path'
    )

    err_msg = re.escape(
        "Untrusted types found in the file: ['skforecast.utils._save_load.Path']."
    )
    with pytest.raises(UntrustedTypesFoundException, match=err_msg):
        load_forecaster(file_name=file_name, trusted=True, verbose=False)


@pytest.mark.parametrize(
    "module, name, loader",
    [
        ('math', 'factorial', None),
        ('math', 'factorial', 'LossNode'),
        ('io', 'StringIO', None),
        ('pandas', 'HDFStore', None),
        ('numpy', 'memmap', None),
        ('module_that_does_not_exist', 'Day', None),
    ],
    ids=[
        'function', 'function, LossNode', 'class of a module not allowed',
        'class imported from a module not allowed', 'numpy class',
        'module not found'
    ]
)
def test_load_forecaster_skops_ValueError_when_object_built_by_calling_a_type_not_allowed(
    module, name, loader, tmp_path
):
    """
    Test ValueError when a skops file builds an object by calling, with
    arguments stored in the file, something other than a class that
    `load_forecaster` allows (a function, a class of a module that is not
    allowed, also when another module imports it, or a name that cannot be
    found), even when its name is in `trusted`. skops does this for the nodes
    `ConstructorFromReduceNode` and `LossNode`, among others. `save_forecaster`
    only writes such objects for classes, such as the pandas offsets. The check
    happens before building any object.
    """
    forecaster = ForecasterRecursive(estimator=LinearRegression(), lags=3)
    y = pd.Series(
        np.arange(20, dtype=float),
        index=pd.date_range('2020-01-01', periods=20, freq='D')
    )
    forecaster.fit(y=y)
    file_name = str(tmp_path / 'forecaster.skops')
    save_forecaster(
        forecaster=forecaster, file_name=file_name, backend='skops', verbose=False
    )
    _replace_offset_in_skops_file(
        file_name, module=module, name=name, new_loader=loader
    )

    err_msg = re.escape(
        f"The file '{file_name}' builds '{module}.{name}' by calling it with "
        f"arguments stored in the file. `load_forecaster` only allows this for "
        f"classes, such as the pandas offsets written by `save_forecaster`, so "
        f"the file was not created by `save_forecaster` or has been modified."
    )
    with pytest.raises(ValueError, match=err_msg):
        load_forecaster(
            file_name=file_name, trusted=[f"{module}.{name}"], verbose=False
        )


def _inject_protocol_0_function_node(file_name, type_module, type_name):
    """
    Rewrite a skops file so that a protocol 0 `FunctionNode` resolves
    `type_module.type_name` from its `content` (which is how skops audits and
    builds it) while its `__module__` and `__class__` name a numpy aggregation
    function, a type of a forecaster, and is used as the key type of a dict so
    skops would call it. A decoy `ObjectNode` of the same name as the target
    makes `_read_skops_file_types` read the target as a type of a forecaster.
    """
    with zipfile.ZipFile(file_name) as file:
        members = {info.filename: file.read(info.filename) for info in file.infolist()}
    schema = json.loads(members['schema.json'])
    schema['protocol'] = 0
    function_node = {
        '__class__': 'mean',
        '__module__': 'numpy',
        '__loader__': 'FunctionNode',
        'content': {'module_path': type_module, 'function': type_name},
    }
    gadget = {
        '__class__': 'dict',
        '__module__': 'builtins',
        '__loader__': 'DictNode',
        'content': {
            'value': {
                '__class__': 'str',
                '__module__': 'builtins',
                '__loader__': 'JsonNode',
                'content': '1',
                'is_json': True,
            }
        },
        'key_types': {
            '__class__': 'list',
            '__module__': 'builtins',
            '__loader__': 'ListNode',
            'content': [function_node],
        },
        'decoy': {
            '__class__': type_name,
            '__module__': type_module,
            '__loader__': 'ObjectNode',
        },
    }
    schema['content']['content']['zz_gadget'] = gadget
    schema['content']['key_types']['content'].append(
        {'__class__': 'str', '__module__': 'builtins', '__loader__': 'TypeNode'}
    )
    members['schema.json'] = json.dumps(schema).encode('utf-8')
    with zipfile.ZipFile(file_name, 'w') as file:
        for member, content in members.items():
            file.writestr(member, content)


def test_load_forecaster_skops_trusted_True_does_not_build_type_named_in_content(
    tmp_path
):
    """
    Test that `trusted=True` does not trust a type that a protocol 0
    `FunctionNode` resolves from its `content` while its `__module__` and
    `__class__` name a type of a forecaster (a numpy aggregation function):
    skops builds the node from the `content`, so a type must not be read with
    one identity and built with another. Loading raises
    UntrustedTypesFoundException listing the type of the `content`.
    """
    forecaster = ForecasterRecursive(estimator=LinearRegression(), lags=3)
    y = pd.Series(
        np.arange(20, dtype=float),
        index=pd.date_range('2020-01-01', periods=20, freq='D')
    )
    forecaster.fit(y=y)
    file_name = str(tmp_path / 'forecaster.skops')
    save_forecaster(
        forecaster=forecaster, file_name=file_name, backend='skops', verbose=False
    )
    _inject_protocol_0_function_node(file_name, 'xgboost.core', 'DMatrix')

    err_msg = re.escape(
        "Untrusted types found in the file: ['xgboost.core.DMatrix']."
    )
    with pytest.raises(UntrustedTypesFoundException, match=err_msg):
        load_forecaster(file_name=file_name, trusted=True, verbose=False)


def test_save_forecaster_NotImplementedError_when_skops_unsupported():
    """
    Test that backend='skops' raises NotImplementedError for forecaster types
    whose underlying estimator skops cannot serialize (e.g. ForecasterStats,
    which wraps a statsmodels model).
    """
    forecaster = _build_fitted_forecaster_stats()
    err_msg = re.escape(
        "backend='skops' is not supported for ForecasterStats."
    )
    with pytest.raises(NotImplementedError, match=err_msg):
        save_forecaster(
            forecaster=forecaster,
            file_name='forecaster',
            backend='skops',
            verbose=False,
        )


@pytest.mark.parametrize(
    'backend, loader',
    [
        ('joblib', 'skforecast.utils._save_load.joblib.load'),
        ('pickle', 'skforecast.utils._save_load.pickle.load'),
        ('skops', 'skops.io.load'),
    ],
    ids=lambda x: f'{x}'
)
@pytest.mark.parametrize(
    'pandas_ge_3', [False, True], ids=lambda x: f'pandas >= 3: {x}'
)
def test_load_forecaster_adds_note_when_file_cannot_be_rebuilt_with_pandas_2(
    backend, loader, pandas_ge_3, tmp_path, monkeypatch
):
    """
    Test that, with pandas 2, the error raised when a file saved with pandas 3
    cannot be rebuilt (simulated here) keeps its type and gets a note with
    the reason, and that no note is added with pandas 3.
    """
    forecaster = ForecasterRecursive(estimator=LinearRegression(), lags=3)
    forecaster.fit(y=pd.Series(np.arange(20, dtype=float)))
    file_name = tmp_path / 'forecaster'
    save_forecaster(forecaster, file_name=str(file_name), backend=backend, verbose=False)
    file_name = next(tmp_path.iterdir())

    def failing_load(*args, **kwargs):
        raise AssertionError()

    monkeypatch.setattr(loader, failing_load)
    monkeypatch.setattr('skforecast.utils._pandas_compat.PANDAS_GE_3', pandas_ge_3)

    trusted = True if backend == 'skops' else None
    with pytest.raises(AssertionError) as exc_info:
        load_forecaster(str(file_name), trusted=trusted, verbose=False)

    notes = getattr(exc_info.value, '__notes__', [])
    if pandas_ge_3:
        assert notes == []
    else:
        assert len(notes) == 1
        assert notes[0].startswith(f"If '{file_name}' was saved with pandas 3, it cannot be loaded")


@pytest.mark.parametrize(
    'extension',
    ['.joblib', '.pkl', '.cloudpickle'],
    ids=lambda x: f'extension: {x}'
)
@pytest.mark.parametrize(
    'module, expected_note',
    [('pytz', True), ('module_that_does_not_exist', False)],
    ids=lambda x: f'{x}'
)
def test_load_forecaster_adds_note_when_pytz_is_not_installed(
    extension, module, expected_note, tmp_path, monkeypatch
):
    """
    Test that the `ModuleNotFoundError` raised when the file needs `pytz`
    and it is not installed (pandas 2 stores some time zones as `pytz`
    objects, and pandas 3 does not install `pytz`) keeps its type and gets a
    note with the reason, and that no note is added when the missing module
    is another one. The file is a minimal pickle that asks for an object of
    the module, so the test does not need `pytz` to be installed.
    """
    file_name = tmp_path / f'forecaster{extension}'
    file_name.write_bytes(f'c{module}\n_p\n.'.encode())
    monkeypatch.setitem(sys.modules, 'pytz', None)

    with pytest.raises(ModuleNotFoundError) as exc_info:
        load_forecaster(str(file_name), verbose=False)

    assert exc_info.value.name == module
    notes = getattr(exc_info.value, '__notes__', [])
    if expected_note:
        assert notes == [
            f"'{file_name}' needs `pytz`, which is not installed. pandas 2 "
            f"stores some time zones as `pytz` objects (for example, "
            f"'Europe/Madrid'), and pandas 3 does not install `pytz`. Install "
            f"it to load the file: pip install pytz"
        ]
    else:
        assert notes == []


def test_save_and_load_forecaster_foundation_without_the_model_passed_by_the_user(
    tmp_path
):
    """
    Test that a ForecasterFoundation created with a model passed in `model`
    is saved without it, also when the model cannot be pickled, with a
    warning when saving and another when loading (none of them with
    `suppress_warnings=True`). The loaded forecaster raises ValueError in
    predict until the model is passed again with `set_model`, and then it
    predicts the same values without being fitted again.
    """
    class UnpicklablePipeline(FakePipeline):

        def __reduce_ex__(self, protocol):
            raise TypeError("cannot pickle 'UnpicklablePipeline' object")

    pipeline = UnpicklablePipeline()
    forecaster = ForecasterFoundation(
        estimator=FoundationModel("autogluon/chronos-2-small", model=pipeline)
    )
    forecaster.fit(
        series=pd.Series(
            np.arange(30, dtype=float),
            index=pd.date_range("2020-01-01", periods=30, freq="D"),
            name="y",
        )
    )
    predictions = forecaster.predict(steps=3)
    file_name = str(tmp_path / "forecaster.joblib")

    warn_msg = re.escape("is not saved with it. After loading, pass the model again")
    with pytest.warns(SaveLoadSkforecastWarning, match=warn_msg) as record_save:
        save_forecaster(forecaster=forecaster, file_name=file_name)
    warn_msg = re.escape("This FoundationModel was saved without the model passed")
    with pytest.warns(SaveLoadSkforecastWarning, match=warn_msg) as record_load:
        forecaster_loaded = load_forecaster(file_name=file_name, verbose=False)

    assert len(record_save) == 1
    assert len(record_load) == 1
    assert forecaster.estimator.adapter._model is pipeline
    assert forecaster_loaded.estimator.adapter._model is None
    assert forecaster_loaded.is_fitted is True

    err_msg = re.escape(
        "was not saved, so this FoundationModel cannot predict. Pass it again "
        "with `set_model(model)` (`forecaster.set_model(model)` in a "
        "ForecasterFoundation)"
    )
    with pytest.raises(ValueError, match=err_msg):
        forecaster_loaded.predict(steps=3)

    forecaster_loaded.set_model(pipeline)

    pd.testing.assert_frame_equal(forecaster_loaded.predict(steps=3), predictions)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        save_forecaster(
            forecaster=forecaster, file_name=file_name, suppress_warnings=True
        )
        load_forecaster(file_name=file_name, verbose=False, suppress_warnings=True)


def test_save_and_load_forecaster_foundation_keeps_the_location_of_the_weights(
    tmp_path
):
    """
    Test that a ForecasterFoundation whose `model` is a local folder saves
    the absolute path of the folder and not the weights loaded from it, so
    that, after loading, the weights are loaded again from that folder.
    """
    weights = tmp_path / "weights"
    weights.mkdir()
    estimator = FoundationModel("autogluon/chronos-2-small", model=str(weights))
    forecaster = ForecasterFoundation(estimator=estimator)
    forecaster.estimator.adapter._model = {"weights": [1.0, 2.0]}  # Lazy load
    file_name = str(tmp_path / "forecaster.joblib")

    save_forecaster(forecaster=forecaster, file_name=file_name)
    forecaster_loaded = load_forecaster(file_name=file_name, verbose=False)

    adapter = forecaster_loaded.estimator.adapter
    assert adapter._model is None
    assert adapter._model_path == str(weights)
    assert adapter._weights_source() == str(weights)
