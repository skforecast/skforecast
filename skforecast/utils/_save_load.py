################################################################################
#                         skforecast.utils._save_load                          #
#                                                                              #
# This work by skforecast team is licensed under the BSD 3-Clause License.     #
################################################################################


from __future__ import annotations
import contextlib
from copy import copy
import dis
from functools import partial
import importlib
import inspect
import json
import os
from packaging.version import Version
from pathlib import Path
import re
import sys
import textwrap
from typing import Any, Callable
import uuid
import warnings
import zipfile
import zoneinfo
import joblib
import pickle
import numpy as np
import pandas as pd
from .. import __version__
from . import _pandas_compat
from ..exceptions import SaveLoadSkforecastWarning, SkforecastVersionWarning
from ._warnings import manage_warnings
from .utils import _get_source_code

# NOTE: Extension of the file written by each backend, and backend inferred from
# each extension when loading (`.pickle` is also read as a pickle file).
_BACKEND_EXTENSIONS = {
    'joblib': '.joblib',
    'pickle': '.pkl',
    'cloudpickle': '.cloudpickle',
    'skops': '.skops',
}
_EXTENSION_BACKENDS = {
    '.cloudpickle': 'cloudpickle',
    '.joblib': 'joblib',
    '.pkl': 'pickle',
    '.pickle': 'pickle',
    '.skops': 'skops',
}

# NOTE: Minimum version of skops for backend='skops'. It must be the minimum
# version of skops in the `test` extra of pyproject.toml, which is the version
# installed by the tests with the minimum versions of the dependencies.
_SKOPS_MIN_VERSION = '0.14'

# NOTE: Types of a skops file that `load_forecaster(..., trusted=True)` trusts,
# besides those that skops trusts by default: the types of a skforecast
# forecaster. Each type is identified by its module, its name and the skops
# node (loader) that builds it, read from the file without building anything.
_SKOPS_ESTIMATOR_LIBRARIES = frozenset({'sklearn', 'lightgbm', 'xgboost', 'catboost'})
# NOTE: Functions and classes of other modules stored by some scikit-learn
# estimators (e.g. `HistGradientBoostingRegressor` with categorical features,
# `SelectKBest`, `StackingRegressor` or `SplineTransformer`), with the skops
# node that builds them.
_SKOPS_ESTIMATOR_TYPES = {
    'functools.partial': 'PartialNode',
    'sklearn.utils.validation.check_array': 'FunctionNode',
    'sklearn.feature_selection._univariate_selection.chi2': 'FunctionNode',
    'sklearn.feature_selection._univariate_selection.f_classif': 'FunctionNode',
    'sklearn.feature_selection._univariate_selection.f_regression': 'FunctionNode',
    'sklearn.feature_selection._univariate_selection.r_regression': 'FunctionNode',
    'sklearn.feature_selection._mutual_info.mutual_info_classif': 'FunctionNode',
    'sklearn.feature_selection._mutual_info.mutual_info_regression': 'FunctionNode',
    'sklearn.utils._bunch.Bunch': 'DictNode',
    'scipy.interpolate._bsplines.BSpline': 'ObjectNode',
    'scipy.interpolate._bsplines._BSpline': 'ObjectNode',
    # NOTE: With scipy 1.17, `BSpline` stores the `asarray` of numpy wrapped by
    # the array API compatibility layer of scipy (attribute `_asarray`).
    'scipy._lib.array_api_compat.numpy._aliases.asarray': 'FunctionNode',
}
_SKOPS_NUMPY_AGGREGATIONS = frozenset({
    'mean', 'median', 'sum', 'prod', 'min', 'max', 'amin', 'amax', 'ptp', 'std',
    'var', 'average', 'nanmean', 'nanmedian', 'nansum', 'nanprod', 'nanmin',
    'nanmax', 'nanstd', 'nanvar',
})
_SKOPS_PANDAS_TYPES = re.compile(
    r"pandas\.(core\.(frame|series|indexes\.\w+)\.)?"
    r"(DataFrame|Series|Index|RangeIndex|DatetimeIndex)"
)
_SKOPS_PANDAS_DTYPES = re.compile(
    r"pandas\.(core\.arrays\.\w+\.)?"
    r"(U?Int(8|16|32|64)|Float(32|64)|Boolean)Dtype"
    r"|pandas\.(_libs\.missing|api\.typing)\.NAType"
)
# NOTE: pandas classes that skops builds by calling them with arguments stored
# in the file, besides the offsets: the intervals of the categories of the
# exogenous variables (e.g. created with `pd.cut`) and their text dtype, in
# files saved by previous versions (it is now decomposed by `_decompose_dtype`).
_SKOPS_PANDAS_CALLED = frozenset({'StringDtype', 'Interval'})
_SKOPS_PANDAS_CALLED_TYPES = re.compile(
    r"pandas\.((core\.arrays\.string_\.)?StringDtype|(_libs\.interval\.)?Interval)"
)
# NOTE: skops nodes that build an object by calling a type with arguments
# stored in the file.
_SKOPS_CONSTRUCTOR_LOADERS = frozenset({
    'ConstructorFromReduceNode', 'LossNode', 'TreeNode', 'QuantileForestNode'
})

# NOTE: Modules whose classes are never built by calling them with arguments
# stored in a skops file, since creating them can access the file system, other
# processes or the network.
_SKOPS_MODULES_NOT_CALLED = frozenset({
    '_io', 'asyncio', 'bz2', 'cloudpickle', 'code', 'codeop', 'ctypes', 'dill',
    'ftplib', 'gzip', 'http', 'importlib', 'io', 'joblib', 'logging', 'lzma',
    'marshal', 'mmap', 'multiprocessing', 'nt', 'os', 'pathlib', 'pickle',
    'posix', 'pty', 'runpy', 'shelve', 'shutil', 'smtplib', 'socket', 'sqlite3',
    'subprocess', 'sys', 'tarfile', 'tempfile', 'threading', 'urllib',
    'webbrowser', 'zipfile',
})


def _decompose_offset(offset: Any) -> Any:
    """
    Replace a generic `pandas.DateOffset` (e.g. `pd.DateOffset(days=7)`), which
    skops cannot serialize, with a plain dict.

    The other pandas offsets (e.g. `Day`, `MonthBegin` or `CustomBusinessDay`)
    and any other value are returned unchanged.

    Parameters
    ----------
    offset : object
        Value to decompose.

    Returns
    -------
    offset : object
        Plain dict with the `n`, `normalize` and keyword arguments of the
        `pandas.DateOffset`, or the value itself. The `offset_type_` key marks a
        decomposed offset.

    """

    if type(offset) is pd.DateOffset:
        offset = {
            'offset_type_': 'DateOffset',
            'n': offset.n,
            'normalize': offset.normalize,
            'kwds': offset.kwds,
        }

    return offset


def _compose_offset(offset: Any) -> Any:
    """
    Rebuild a `pandas.DateOffset` from the dict produced by `_decompose_offset`.

    Parameters
    ----------
    offset : object
        Plain dict representation of the `pandas.DateOffset`, as returned by
        `_decompose_offset`, or a value that was not decomposed.

    Returns
    -------
    offset : object
        Reconstructed `pandas.DateOffset`. A value that was not decomposed is
        returned unchanged.

    """

    if isinstance(offset, dict) and offset.get('offset_type_') == 'DateOffset':
        offset = pd.DateOffset(
            n=offset['n'], normalize=offset['normalize'], **offset['kwds']
        )

    return offset


def _decompose_index(index: pd.Index) -> dict[str, Any]:
    """
    Decompose a pandas Index into a plain dict that skops can serialize.

    A `DatetimeIndex` stores its values as integers since the epoch (UTC)
    together with their unit, time zone name and frequency, a `RangeIndex`
    stores its `start`, `stop`, and `step`, and any other index type stores its
    values as a list.

    Parameters
    ----------
    index : pandas Index
        Index to decompose.

    Returns
    -------
    payload : dict
        Plain dict representation of the index. The `index_type_` key
        (`'datetime'`, `'range'`, or `'other'`) selects how it is rebuilt.

    """

    if isinstance(index, pd.DatetimeIndex):
        # NOTE: The time zone is stored by name, since skops cannot serialize
        # the time zone objects. A time zone that cannot be rebuilt from its
        # name (e.g. from dateutil, or a datetime.timezone with a custom name)
        # raises an error here, instead of failing or changing when loading.
        tz = None if index.tz is None else str(index.tz)
        tz_zoneinfo = isinstance(index.tz, zoneinfo.ZoneInfo)
        if tz is not None:
            try:
                tz_rebuilt = zoneinfo.ZoneInfo(tz) if tz_zoneinfo else tz
                is_rebuilt = (
                    pd.DatetimeTZDtype(unit=index.unit, tz=tz_rebuilt) == index.dtype
                )
            except (KeyError, ValueError):
                is_rebuilt = False
            if not is_rebuilt:
                raise ValueError(
                    f"The time zone {index.tz!r} of the index cannot be saved with "
                    f"backend='skops' because it cannot be rebuilt from its name "
                    f"{tz!r}. Convert the index to a named time zone (e.g. "
                    f"'Europe/Madrid') or use another backend."
                )
        payload = {
            'index_type_': 'datetime',
            'index': index.asi8,
            'unit': index.unit,
            'tz': tz,
            'tz_zoneinfo': tz_zoneinfo,
            'freq': _decompose_offset(index.freq),
            'index_name': index.name,
        }
    elif isinstance(index, pd.RangeIndex):
        payload = {
            'index_type_': 'range',
            'range': [index.start, index.stop, index.step],
            'index_name': index.name,
        }
    else:
        payload = {
            'index_type_': 'other',
            'index': index.to_list(),
            'index_name': index.name,
        }

    return payload


def _check_time_zone_name(tz: Any) -> None:
    """
    Check that a time zone name read from a skops file is one that
    `save_forecaster` writes: `'UTC'`, a fixed offset (e.g. `'UTC+01:00'` or
    `'+01:00'`) or a named time zone (e.g. `'Europe/Madrid'`). Any other value
    raises an error instead of being passed to pandas, which reads some names
    (those with the `'dateutil/'` prefix) as the path of a file.

    Parameters
    ----------
    tz : object
        Time zone name read from the file.

    Returns
    -------
    None

    """

    is_fixed_offset = (
        isinstance(tz, str)
        and re.fullmatch(r"(UTC)?[+-]\d{2}:\d{2}(:\d{2}(\.\d{1,6})?)?", tz) is not None
    )
    is_named = (
        isinstance(tz, str)
        and re.fullmatch(r"[A-Za-z][A-Za-z0-9_+-]*(/[A-Za-z0-9_+-]+)*", tz) is not None
        and not tz.startswith('dateutil/')
    )
    if not (is_fixed_offset or is_named):
        raise ValueError(
            f"The time zone {tz!r} stored in the file is not valid. "
            f"`save_forecaster` only writes 'UTC', fixed offsets (e.g. "
            f"'UTC+01:00') and named time zones (e.g. 'Europe/Madrid'), so the "
            f"file was not created by `save_forecaster` or has been modified."
        )


def _compose_index(payload: dict[str, Any]) -> pd.Index:
    """
    Rebuild a pandas Index from the dict produced by `_decompose_index`.

    Parameters
    ----------
    payload : dict
        Plain dict representation of the index, as returned by
        `_decompose_index`.

    Returns
    -------
    index : pandas Index
        Reconstructed index, matching the original type: `DatetimeIndex` (with
        its time zone and frequency restored), `RangeIndex`, or a generic
        `Index`.

    """

    if payload['index_type_'] == 'datetime':
        if 'unit' in payload:
            values = np.asarray(payload['index'], dtype=np.int64)
            index = pd.DatetimeIndex(values.view(f"M8[{payload['unit']}]"))
            if payload['tz'] is not None:
                tz = payload['tz']
                _check_time_zone_name(tz)
                if payload['tz_zoneinfo']:
                    tz = zoneinfo.ZoneInfo(tz)
                index = index.tz_localize('UTC').tz_convert(tz)
        else:
            # NOTE: Files saved with skforecast < 0.26 store the timestamps as
            # strings, which only keep the UTC offset of each one. They are
            # rebuilt with the offset of the first one (or without time zone).
            index = pd.to_datetime(payload['index'], format='ISO8601', utc=True)
            index = index.tz_convert(pd.Timestamp(payload['index'][0]).tz)
        index = pd.DatetimeIndex(
            index, freq=_compose_offset(payload['freq']), name=payload['index_name']
        )
    elif payload['index_type_'] == 'range':
        start, stop, step = payload['range']
        index = pd.RangeIndex(
            start=start, stop=stop, step=step, name=payload['index_name']
        )
    else:
        index = pd.Index(payload['index'], name=payload['index_name'])

    return index


def _decompose_pandas_object(
    obj: pd.Series | pd.DataFrame | pd.Index
) -> dict[str, Any]:
    """
    Decompose a pandas object into a plain dict that skops can serialize.

    The values are kept as a numpy array (serialized natively by skops, preserving
    dtype) and the index is decomposed with `_decompose_index`. The `object_type_`
    marker records the original type so `_compose_pandas_object` can invert it.

    Note that `to_numpy()` collapses a DataFrame to a single dtype, so per-column
    dtypes are not preserved. This is fine for the attributes this is used on
    (`last_window_` is homogeneous numeric, `training_range_` is an Index).

    Parameters
    ----------
    obj : pandas Series, pandas DataFrame, pandas Index
        Object to decompose.

    Returns
    -------
    payload : dict
        Plain dict representation of `obj`.

    """

    if isinstance(obj, pd.DataFrame):
        payload = {
            'object_type_': 'DataFrame',
            'data': obj.to_numpy(),
            'columns': obj.columns.to_list(),
            **_decompose_index(obj.index),
        }
    elif isinstance(obj, pd.Series):
        payload = {
            'object_type_': 'Series',
            'data': obj.to_numpy(),
            'name': obj.name,
            **_decompose_index(obj.index),
        }
    else:
        payload = {
            'object_type_': 'Index',
            **_decompose_index(obj),
        }

    return payload


def _compose_pandas_object(
    payload: dict[str, Any]
) -> pd.Series | pd.DataFrame | pd.Index:
    """
    Rebuild a pandas object from the dict produced by `_decompose_pandas_object`.

    Parameters
    ----------
    payload : dict
        Plain dict representation of the pandas object, including the
        `object_type_` type marker.

    Returns
    -------
    obj : pandas Series, pandas DataFrame, pandas Index
        Reconstructed pandas object, matching the original type.

    """

    index = _compose_index(payload)

    if payload['object_type_'] == 'DataFrame':
        obj = pd.DataFrame(
            data=payload['data'], index=index, columns=payload['columns']
        )
    elif payload['object_type_'] == 'Series':
        obj = pd.Series(data=payload['data'], index=index, name=payload['name'])
    else:
        obj = index

    return obj


def _decompose_dtype(dtype: Any) -> Any:
    """
    Replace a pandas dtype that skops cannot serialize with a plain dict.

    A `CategoricalDtype` stores its categories as a numpy ndarray and whether
    they are ordered, a `StringDtype` its storage and missing value (skops
    cannot load `pd.NA` with pandas 3), while an `ArrowDtype` or a
    `DatetimeTZDtype` stores its name. Any other dtype is returned unchanged.

    Parameters
    ----------
    dtype : object
        Dtype to decompose.

    Returns
    -------
    dtype : object
        Plain dict representation of the dtype, or the dtype itself if skops
        can serialize it. The `dtype_type_` key (`'category'`, `'string'` or
        `'name'`) selects how it is rebuilt.

    """

    if isinstance(dtype, pd.CategoricalDtype):
        dtype = {
            'dtype_type_': 'category',
            'categories': dtype.categories.to_numpy(),
            'ordered': dtype.ordered,
        }
    elif isinstance(dtype, pd.StringDtype):
        dtype = {
            'dtype_type_': 'string',
            'storage': dtype.storage,
            'na_value': 'NA' if dtype.na_value is pd.NA else 'nan',
        }
    elif isinstance(dtype, (pd.ArrowDtype, pd.DatetimeTZDtype)):
        dtype = {'dtype_type_': 'name', 'name': str(dtype)}

    return dtype


def _compose_dtype(dtype: Any) -> Any:
    """
    Rebuild a pandas dtype from the dict produced by `_decompose_dtype`.

    Parameters
    ----------
    dtype : object
        Plain dict representation of the dtype, as returned by
        `_decompose_dtype`, or a dtype that was not decomposed.

    Returns
    -------
    dtype : object
        Reconstructed dtype. A dtype that was not decomposed is returned
        unchanged.

    """

    if isinstance(dtype, dict) and dtype.get('dtype_type_') == 'category':
        dtype = pd.CategoricalDtype(
            categories=dtype['categories'], ordered=dtype['ordered']
        )
    elif isinstance(dtype, dict) and dtype.get('dtype_type_') == 'string':
        storage = dtype.get('storage')
        na_value = dtype.get('na_value')
        if storage not in ('python', 'pyarrow') or na_value not in ('NA', 'nan'):
            raise ValueError(
                f"The string dtype stored in the file is not valid (storage "
                f"{storage!r}, na_value {na_value!r}). `save_forecaster` only "
                f"writes the storages 'python' and 'pyarrow' and the missing "
                f"values 'NA' and 'nan', so the file was not created by "
                f"`save_forecaster` or has been modified."
            )
        dtype = pd.StringDtype(
            storage=storage, na_value=pd.NA if na_value == 'NA' else np.nan
        )
    elif isinstance(dtype, dict) and dtype.get('dtype_type_') == 'name':
        # NOTE: `_decompose_dtype` only writes the names of pyarrow dtypes (e.g.
        # 'timestamp[ns, tz=+01:00][pyarrow]') and of time zone aware dtypes
        # (e.g. 'datetime64[ns, Europe/Madrid]'). The time zone of a time zone
        # aware dtype is checked before the name is passed to pandas, which
        # reads it. A pyarrow name is parsed by `ArrowDtype` only, since
        # `pandas_dtype` also tries other dtypes that read a time zone (e.g.
        # 'interval[datetime64[ns, <tz>]][pyarrow]'), except 'string[pyarrow]',
        # the name of `pd.ArrowDtype(pa.string())`, which pandas has always
        # rebuilt as a `StringDtype`. `ArrowDtype` does not read the time zone,
        # so it is checked in the dtype built.
        name = str(dtype['name'])
        tz_datetime64 = re.fullmatch(r"datetime64\[(s|ms|us|ns), (.+)\]", name)
        if tz_datetime64 is not None:
            _check_time_zone_name(tz_datetime64.group(2))
            dtype = pd.api.types.pandas_dtype(name)
        elif name == 'string[pyarrow]':
            dtype = pd.api.types.pandas_dtype(name)
        elif name.endswith('[pyarrow]'):
            dtype = pd.ArrowDtype.construct_from_string(name)
            if getattr(dtype.pyarrow_dtype, 'tz', None) is not None:
                _check_time_zone_name(dtype.pyarrow_dtype.tz)
        else:
            raise ValueError(
                f"The dtype {name!r} stored in the file is not valid. "
                f"`save_forecaster` only writes the names of pyarrow dtypes and "
                f"of time zone aware dtypes, so the file was not created by "
                f"`save_forecaster` or has been modified."
            )

    return dtype


def _skops_decompose_forecaster(forecaster: object) -> object:
    """
    Return a shallow copy of a forecaster whose attributes that skops cannot
    serialize are replaced with plain dicts. The forecaster itself is not
    modified.

    The decomposed attributes are:

    - `last_window_` and `training_range_`, which may be a pandas object
    (single-series forecasters) or a dict of pandas objects (multi-series
    forecasters).
    - `exog_dtypes_in_` and `exog_dtypes_out_`, whose categorical, string,
    pyarrow and time zone aware dtypes are decomposed with `_decompose_dtype`.
    - `index_freq_`, `offset` and `window_size`, when they are a generic
    `pandas.DateOffset` (`offset` and `window_size` in `ForecasterEquivalentDate`).

    Parameters
    ----------
    forecaster : Forecaster
        Forecaster created with skforecast library.

    Returns
    -------
    forecaster_decomposed : Forecaster
        Shallow copy of the forecaster with the decomposed attributes.

    """

    forecaster_decomposed = copy(forecaster)
    for attr in ('last_window_', 'training_range_'):
        value = getattr(forecaster, attr, None)
        if isinstance(value, dict):
            value = {k: _decompose_pandas_object(v) for k, v in value.items()}
        elif isinstance(value, (pd.Series, pd.DataFrame, pd.Index)):
            value = _decompose_pandas_object(value)
        else:
            continue
        setattr(forecaster_decomposed, attr, value)
    for attr in ('exog_dtypes_in_', 'exog_dtypes_out_'):
        value = getattr(forecaster, attr, None)
        if isinstance(value, dict):
            value = {k: _decompose_dtype(v) for k, v in value.items()}
            setattr(forecaster_decomposed, attr, value)
    for attr in ('index_freq_', 'offset', 'window_size'):
        if hasattr(forecaster, attr):
            value = _decompose_offset(getattr(forecaster, attr))
            setattr(forecaster_decomposed, attr, value)

    return forecaster_decomposed


def _skops_reconstruct_forecaster(forecaster: object) -> None:
    """
    Rebuild the attributes of a forecaster decomposed by
    `_skops_decompose_forecaster`.

    Operates in place on `last_window_`, `training_range_`, `exog_dtypes_in_`,
    `exog_dtypes_out_`, `index_freq_`, `offset` and `window_size`. The
    `object_type_` marker key distinguishes a single decomposed object from a
    multi-series dict of decomposed objects.

    Parameters
    ----------
    forecaster : Forecaster
        Forecaster loaded from a skops file.

    Returns
    -------
    None

    """

    for attr in ('last_window_', 'training_range_'):
        value = getattr(forecaster, attr, None)
        if not isinstance(value, dict):
            continue
        if 'object_type_' in value and 'index_type_' in value:
            value = _compose_pandas_object(value)
        else:
            value = {k: _compose_pandas_object(v) for k, v in value.items()}
        setattr(forecaster, attr, value)
    for attr in ('exog_dtypes_in_', 'exog_dtypes_out_'):
        value = getattr(forecaster, attr, None)
        if isinstance(value, dict):
            value = {k: _compose_dtype(v) for k, v in value.items()}
            setattr(forecaster, attr, value)
    for attr in ('index_freq_', 'offset', 'window_size'):
        if hasattr(forecaster, attr):
            setattr(forecaster, attr, _compose_offset(getattr(forecaster, attr)))


def _import_skops_io() -> Any:
    """
    Import `skops.io` for backend='skops', checking that skops is installed
    and that its version is at least `_SKOPS_MIN_VERSION`.

    Returns
    -------
    skops_io : module
        The `skops.io` module.

    """

    try:
        import skops
        import skops.io
    except ImportError as exc:
        raise ImportError(
            f"'skops' is required for backend='skops' but is not installed. "
            f"Install it with: pip install \"skops>={_SKOPS_MIN_VERSION}\""
        ) from exc

    if Version(skops.__version__) < Version(_SKOPS_MIN_VERSION):
        raise ImportError(
            f"backend='skops' requires skops {_SKOPS_MIN_VERSION} or later, but "
            f"version {skops.__version__} is installed. Upgrade it with: "
            f"pip install --upgrade \"skops>={_SKOPS_MIN_VERSION}\""
        )

    return skops.io


def _read_skops_file_types(file_name: str | Path) -> dict[str, set[str]]:
    """
    Read the types stored in a skops file and the skops nodes (loaders) that
    build them, from the `schema.json` member of the file, without building
    any object.

    Parameters
    ----------
    file_name : str, Path
        Name of the skops file.

    Returns
    -------
    file_types : dict
        Name of each type (`'module.name'`) and the set of loaders that build
        it. A node is listed with its `__module__` and `__class__`, and a
        `FunctionNode` of protocol 0 also with the module and name of its
        `content`, which is the name `skops.io.get_untrusted_types` lists.

    """

    with zipfile.ZipFile(file_name) as file:
        schema = json.loads(file.read('schema.json'))

    file_types = {}
    nodes = [schema]
    while nodes:
        node = nodes.pop()
        if isinstance(node, dict):
            if '__loader__' in node and '__class__' in node:
                loader = str(node['__loader__'])
                type_names = [f"{node.get('__module__')}.{node['__class__']}"]
                # NOTE: skops audits and builds a `FunctionNode` of protocol 0
                # with the module and name stored in its `content`, not with
                # `__module__` and `__class__`, so it is registered with both,
                # and a type cannot be checked with one loader and built with
                # another.
                content = node.get('content')
                if (
                    loader == 'FunctionNode'
                    and isinstance(content, dict)
                    and 'module_path' in content
                    and 'function' in content
                ):
                    type_names.append(f"{content['module_path']}.{content['function']}")
                for type_name in type_names:
                    file_types.setdefault(type_name, set()).add(loader)
            nodes.extend(node.values())
        elif isinstance(node, list):
            nodes.extend(node)

    return file_types


def _resolve_skops_type(type_name: str) -> Any:
    """
    Find the object that skops builds for a type of a skops file, as skops
    does: import the module named in the file and get the name from it.

    Parameters
    ----------
    type_name : str
        Name of the type, as listed by `skops.io.get_untrusted_types`.

    Returns
    -------
    obj : object
        The object, or None if the module cannot be imported or the name
        cannot be found.

    """

    module, _, name = type_name.rpartition('.')
    try:
        obj = getattr(importlib.import_module(module), name)
    except Exception:
        obj = None

    return obj


def _is_skops_forecaster_type(type_name: str, loaders: set[str]) -> bool:
    """
    Check if a type of a skops file is one of the types of a skforecast
    forecaster, which `load_forecaster(..., trusted=True)` trusts: skforecast
    classes, the pandas types (index, Series and DataFrame types, the nullable
    and text dtypes of the exogenous variables, the intervals of their
    categories and the offsets of the frequency, with the `datetime.timedelta`
    and `datetime.time` they contain), `dict` as the type of the exogenous
    variables, `numpy.dtype`, the numpy aggregation functions (e.g. the
    `agg_func` of `ForecasterEquivalentDate`) and the estimators of
    scikit-learn, LightGBM, XGBoost and CatBoost, with the functions and
    classes of other modules that some of them store (see
    `_SKOPS_ESTIMATOR_TYPES`). Every node that builds the type must be of the
    expected kind, and the classes of skforecast, of the estimator libraries
    and the pandas offsets must be defined in the module named in the file
    (which is imported to check it; no other module is imported).

    Parameters
    ----------
    type_name : str
        Name of the type, as listed by `skops.io.get_untrusted_types`.
    loaders : set
        skops nodes (loaders) that build the type in the file.

    Returns
    -------
    is_forecaster_type : bool
        True if the type is one of the types of a skforecast forecaster.

    """

    module, _, name = type_name.rpartition('.')
    library = module.split('.')[0]

    if type_name in _SKOPS_ESTIMATOR_TYPES:
        allowed_loaders = {_SKOPS_ESTIMATOR_TYPES[type_name]}
    elif library == 'skforecast':
        allowed_loaders = {'ObjectNode'}
    elif library in _SKOPS_ESTIMATOR_LIBRARIES:
        allowed_loaders = {'ObjectNode', 'TreeNode'}
    elif (
        _SKOPS_PANDAS_TYPES.fullmatch(type_name)
        or type_name == 'collections.OrderedDict'
    ):
        allowed_loaders = {'TypeNode'}
    elif type_name == 'builtins.dict':
        allowed_loaders = {'TypeNode', 'DictNode'}
    elif _SKOPS_PANDAS_DTYPES.fullmatch(type_name):
        allowed_loaders = {'ObjectNode'}
    elif (
        module == 'pandas._libs.tslibs.offsets'
        or _SKOPS_PANDAS_CALLED_TYPES.fullmatch(type_name)
        or type_name in ('datetime.timedelta', 'datetime.time')
    ):
        allowed_loaders = {'ConstructorFromReduceNode'}
    elif type_name == 'numpy.dtype':
        allowed_loaders = {'DTypeNode'}
    elif module == 'numpy' and name in _SKOPS_NUMPY_AGGREGATIONS:
        allowed_loaders = {'FunctionNode'}
    else:
        allowed_loaders = set()

    if not loaders or not loaders <= allowed_loaders:
        return False

    if type_name not in _SKOPS_ESTIMATOR_TYPES and (
        library == 'skforecast'
        or library in _SKOPS_ESTIMATOR_LIBRARIES
        or module == 'pandas._libs.tslibs.offsets'
    ):
        # NOTE: The module of a class can import classes of other libraries.
        # skops writes the module where the class is defined, so the class
        # found with the module and name of the file must be defined there.
        cls = _resolve_skops_type(type_name)
        if not (
            isinstance(cls, type)
            and cls.__module__ == module
            and cls.__name__ == name
        ):
            return False

    return True


def _is_class_called(module: str, name: str) -> bool:
    """
    Check if a class can be built by calling it with arguments stored in a
    skops file: the classes of the modules in `_SKOPS_MODULES_NOT_CALLED`
    cannot, and of pandas and numpy, only the pandas offsets and the classes
    in `_SKOPS_PANDAS_CALLED` can, which are the only ones that skops writes
    this way in a forecaster (since pandas 3, the module of most pandas
    classes is `pandas`, wherever they are defined).

    Parameters
    ----------
    module : str
        Name of the module of the class.
    name : str
        Name of the class.

    Returns
    -------
    is_called : bool
        True if the class can be built this way.

    """

    library = module.split('.')[0]
    if library == 'pandas':
        return module == 'pandas._libs.tslibs.offsets' or name in _SKOPS_PANDAS_CALLED
    if library == 'numpy':
        return False

    return library not in _SKOPS_MODULES_NOT_CALLED


def _check_skops_constructors(
    file_name: str | Path,
    file_types: dict[str, set[str]],
    types_not_trusted: set[str]
) -> None:
    """
    Check the objects of a skops file that skops builds by calling a type with
    arguments stored in the file (the nodes in `_SKOPS_CONSTRUCTOR_LOADERS`).
    `save_forecaster` only writes such objects for classes (e.g. the pandas
    offsets), so the target must be a class, and it must not belong to a
    module whose classes can access the file system, other processes or the
    network when they are created (see `_is_class_called`). The check runs on
    the types that skops is going to build, so it does not import any module
    that skops would not import.

    Parameters
    ----------
    file_name : str, Path
        Name of the skops file.
    file_types : dict
        Types of the file and the skops nodes that build them, as returned by
        `_read_skops_file_types`.
    types_not_trusted : set
        Types of the file that skops does not build, because they are not
        trusted.

    Returns
    -------
    None

    """

    for type_name, loaders in file_types.items():
        if not loaders & _SKOPS_CONSTRUCTOR_LOADERS or type_name in types_not_trusted:
            continue
        # NOTE: The module written in the file and the module where the class
        # is defined are both checked, since a module can import classes of
        # another one.
        is_allowed = False
        module, _, name = type_name.rpartition('.')
        if _is_class_called(module, name):
            cls = _resolve_skops_type(type_name)
            is_allowed = (
                isinstance(cls, type)
                and _is_class_called(cls.__module__, cls.__name__)
            )
        if not is_allowed:
            raise ValueError(
                f"The file '{file_name}' builds '{type_name}' by calling it with "
                f"arguments stored in the file. `load_forecaster` only allows this "
                f"for classes, such as the pandas offsets written by "
                f"`save_forecaster`, so the file was not created by "
                f"`save_forecaster` or has been modified."
            )


def _check_loaded_forecaster(forecaster: object, file_name: str | Path) -> None:
    """
    Check that the object loaded from a file is a skforecast forecaster (an
    instance of a skforecast forecaster class or of a subclass of one).

    Parameters
    ----------
    forecaster : object
        Object loaded from the file.
    file_name : str, Path
        Name of the file.

    Returns
    -------
    None

    """

    is_forecaster = any(
        cls.__module__.split('.')[0] == 'skforecast'
        and cls.__name__.startswith('Forecaster')
        for cls in type(forecaster).__mro__
    )
    if not is_forecaster:
        raise TypeError(
            f"'{file_name}' does not contain a skforecast forecaster. It contains "
            f"an object of type "
            f"'{type(forecaster).__module__}.{type(forecaster).__qualname__}'."
        )


def _get_source_with_imports(fun: Callable) -> tuple[str, list[str]]:
    """
    Return the source code of a function preceded by the import statements of
    the modules, functions and classes it uses from its global namespace, so
    that the code can be saved as a module that works on its own.

    Parameters
    ----------
    fun : Callable
        Function whose source code is returned.

    Returns
    -------
    source_code : str
        Source code of the function, preceded by the import statements.
    names_not_imported : list
        Names of the other objects the function uses from outside its body,
        which cannot be written as an import: global variables that are not a
        module, function or class of an importable module, and variables of
        an enclosing function.

    """

    def get_global_names(code):
        # NOTE: The names are read from the bytecode, including nested code
        # (comprehensions, generator expressions and lambdas), because
        # `inspect.getclosurevars` misses nested code and takes attribute names
        # (e.g. `month` in `index.month`) as global variables.
        global_names = {
            instruction.argval
            for instruction in dis.get_instructions(code)
            if instruction.opname in ('LOAD_GLOBAL', 'LOAD_NAME')
        }
        for constant in code.co_consts:
            if inspect.iscode(constant):
                global_names |= get_global_names(constant)

        return global_names

    # NOTE: The source code is compiled as a module, so that the names used in
    # the signature (annotations and default values) and in the decorators,
    # which are evaluated when the module is imported, are also read.
    # `dont_inherit` avoids `from __future__ import annotations` of this module,
    # which would compile the annotations as strings.
    source_code = inspect.getsource(fun)
    module_code = compile(
        textwrap.dedent(source_code), '<string>', 'exec', dont_inherit=True
    )
    imports = []
    names_not_imported = list(fun.__code__.co_freevars)
    for name in sorted(get_global_names(module_code) - set(names_not_imported)):
        if name not in fun.__globals__:
            # Builtins and undefined names
            continue
        value = fun.__globals__[name]
        if value is fun:
            continue
        if inspect.ismodule(value):
            if value.__name__ == name:
                imports.append(f"import {name}")
            else:
                imports.append(f"import {value.__name__} as {name}")
            continue
        module_name = getattr(value, '__module__', None)
        object_name = getattr(value, '__qualname__', None)
        module = sys.modules.get(module_name) if isinstance(module_name, str) else None
        is_importable = (
            module_name != '__main__'
            and isinstance(object_name, str)
            and getattr(module, object_name, None) is value
        )
        if is_importable and object_name == name:
            imports.append(f"from {module_name} import {name}")
        elif is_importable:
            imports.append(f"from {module_name} import {object_name} as {name}")
        else:
            names_not_imported.append(name)

    if imports:
        source_code = "\n".join(sorted(imports)) + "\n\n\n" + source_code

    return source_code, names_not_imported


@manage_warnings
def save_forecaster(
    forecaster: object,
    file_name: str,
    backend: str = 'joblib',
    save_custom_functions: bool = True,
    verbose: bool = False,
    suppress_warnings: bool = False
) -> None:
    """
    Save forecaster model to disk. Custom functions used to create weights that
    are defined in the `'__main__'` namespace (e.g. a notebook or a script run
    directly) are saved as .py files next to the forecaster file, since they
    cannot be re-imported when the forecaster is loaded in a different session.
    Functions imported from a module are restored automatically and are not
    exported. When `backend='cloudpickle'`, custom functions are embedded in the
    saved file and no .py files are created.

    Parameters
    ----------
    forecaster : Forecaster
        Forecaster created with skforecast library.
    file_name : str
        File name given to the object. The extension of the `backend` is added
        to the name (e.g. `'model_v1.2'` is saved as `'model_v1.2.joblib'`). If
        the name already ends with a backend extension (`.joblib`, `.pkl`,
        `.pickle`, `.cloudpickle` or `.skops`), it is replaced by the extension
        of the `backend`.
    backend : str, default 'joblib'
        Serialization backend used to save the forecaster.

        - If `'joblib'`, the forecaster is saved using joblib (extension
        `.joblib`).
        - If `'pickle'`, the forecaster is saved using pickle (extension
        `.pkl`).
        - If `'cloudpickle'`, the forecaster is saved using cloudpickle
        (extension `.cloudpickle`). Custom functions and user-defined classes
        are embedded in the file, so no separate `.py` files are needed.
        Requires `cloudpickle` to be installed.
        - If `'skops'`, the forecaster is saved using skops (extension
        `.skops`). Unlike joblib, pickle and cloudpickle, loading the file
        does not run code stored in it, unless a type that allows it is
        trusted (see the `trusted` argument of `load_forecaster`). The
        attributes that skops cannot serialize (`last_window_` and
        `training_range_`, the categorical, string, pyarrow and time zone aware
        dtypes of the exogenous variables, and generic `pandas.DateOffset`
        objects) are decomposed into plain types before saving and rebuilt on
        load. The time zone of the index is stored by its name, so it must be a
        named time zone (e.g. `'Europe/Madrid'` or `'UTC'`). Not supported for
        `ForecasterStats`, `ForecasterRnn`, or `ForecasterFoundation`, whose
        underlying estimators (statsmodels, Keras, or a foundation model) embed
        objects that skops cannot serialize. Requires `skops` 0.14 or later.
    save_custom_functions : bool, default True
        If True, save custom functions used in the forecaster (weight_func) as
        .py files in the folder of `file_name`, but only those defined in the
        `'__main__'` namespace. These functions need to be imported in the
        environment where the forecaster is going to be loaded (e.g. with
        `from models.custom_weights import custom_weights` if the forecaster is
        saved in the folder `models`). Has no effect when `backend='cloudpickle'`.
    verbose : bool, default False
        Print summary about the forecaster saved.
    suppress_warnings : bool, default False
        If `True`, skforecast warnings will be suppressed. See
        skforecast.exceptions.warn_skforecast_categories for more information.

    Returns
    -------
    None

    Notes
    -----
    The forecaster is first written to a temporary file in the folder of
    `file_name`, which replaces `file_name` only once it is complete: if
    saving fails, no partial file is left, and a file saved before with the
    same name is kept.

    A `ForecasterFoundation` is saved without the weights that its adapter
    loads: they are loaded again on the first `predict` after loading the
    forecaster, so the machine where it is loaded needs the backend installed
    and the weights in its cache, or a connection to download them (with the
    credentials, for the models that require them). A model passed by the
    user in the `model` argument of `FoundationModel` is not saved either
    (a `SaveLoadSkforecastWarning` is issued): after loading the forecaster,
    pass it again with its `set_model` method before predicting. To save
    it, write the model to disk and pass that location in `model`.

    """

    if backend not in _BACKEND_EXTENSIONS:
        raise ValueError(
            f"Invalid `backend` argument: '{backend}'. Valid options are: "
            f"{', '.join(repr(b) for b in sorted(_BACKEND_EXTENSIONS))}."
        )

    # NOTE: Only a known backend extension is replaced, so that the dots in the
    # name are kept (e.g. 'model_v1.2' is saved as 'model_v1.2.joblib').
    file_name = Path(file_name)
    extension = _BACKEND_EXTENSIONS[backend]
    if file_name.suffix.lower() in _EXTENSION_BACKENDS:
        file_name = file_name.with_suffix(extension)
    else:
        file_name = file_name.with_name(file_name.name + extension)

    # Checks that can fail, done before any file is created
    if backend == 'cloudpickle':
        try:
            import cloudpickle
        except ImportError as exc:
            raise ImportError(
                "'cloudpickle' is required for backend='cloudpickle' but is not "
                "installed. Install it with: pip install cloudpickle"
            ) from exc
    elif backend == 'skops':
        unsupported_forecasters = {
            'ForecasterStats', 'ForecasterRnn', 'ForecasterFoundation'
        }
        if type(forecaster).__name__ in unsupported_forecasters:
            raise NotImplementedError(
                f"backend='skops' is not supported for {type(forecaster).__name__}. "
                f"Its underlying estimator (statsmodels, Keras, or a foundation "
                f"model) embeds objects that skops cannot serialize. Use "
                f"backend='joblib', 'pickle', or 'cloudpickle' instead."
            )
        skops_io = _import_skops_io()
        skops_forecaster = _skops_decompose_forecaster(forecaster)

    # Save forecaster
    # NOTE: The forecaster is written to a temporary file in the same folder,
    # which replaces `file_name` only once it is complete, so that a failure
    # leaves no partial file and keeps a file saved before with the same name
    # (`os.replace` is atomic only within the same file system).
    tmp_file_name = file_name.with_name(f"{file_name.name}.{uuid.uuid4().hex}.tmp")
    file = open(tmp_file_name, 'xb')
    try:
        with file:
            if backend == 'joblib':
                joblib.dump(forecaster, filename=file)
            elif backend == 'pickle':
                pickle.dump(forecaster, file)
            elif backend == 'cloudpickle':
                cloudpickle.dump(forecaster, file)
            else:
                skops_io.dump(skops_forecaster, file)
        os.replace(tmp_file_name, file_name)
    except BaseException:
        with contextlib.suppress(OSError):
            os.remove(tmp_file_name)
        raise

    if backend != 'cloudpickle':
        if hasattr(forecaster, 'weight_func') and forecaster.weight_func is not None:
            funs = (
                set(forecaster.weight_func.values())
                if isinstance(forecaster.weight_func, dict)
                else {forecaster.weight_func}
            )
            # NOTE: Only functions defined in the '__main__' namespace (notebook/script)
            # cannot be re-imported when the forecaster is loaded in a different
            # session, so they are the only ones that need the .py export / warning.
            # Functions from importable modules are restored automatically by
            # joblib/pickle (by reference). A `functools.partial` is restored from
            # the function it wraps, so that function is the one exported. Lambda
            # functions, callable objects and functions whose source code is not
            # available (e.g. defined in the Python console) cannot be exported
            # as a module.
            main_funs = set()
            main_callables_not_exportable = []
            for fun in funs:
                if isinstance(fun, partial):
                    fun = fun.func
                if getattr(fun, '__module__', None) != '__main__':
                    continue
                if (
                    inspect.isfunction(fun)
                    and fun.__name__.isidentifier()
                    and _get_source_code(fun) is not None
                ):
                    main_funs.add(fun)
                else:
                    main_callables_not_exportable.append(fun)
            main_funs = sorted(main_funs, key=lambda f: f.__name__)
            if save_custom_functions:
                if main_funs:
                    saved_files = []
                    for fun in main_funs:
                        fun_file_name = file_name.parent / f"{fun.__name__}.py"
                        source_code, names_not_imported = _get_source_with_imports(fun)
                        with open(fun_file_name, 'w', encoding='utf-8') as file:
                            file.write(source_code)
                        saved_files.append(fun_file_name)
                        if names_not_imported:
                            warnings.warn(
                                f"The custom function '{fun.__name__}' uses objects "
                                f"defined outside its body that cannot be saved in "
                                f"'{fun_file_name}': "
                                f"{', '.join(repr(n) for n in names_not_imported)}. "
                                f"Define them inside the function, or save the "
                                f"forecaster with backend='cloudpickle', which "
                                f"stores the function together with the objects "
                                f"it uses.",
                                SaveLoadSkforecastWarning
                            )
                    saved_files_names = ', '.join(f"'{f}'" for f in saved_files)
                    warnings.warn(
                        "Custom function(s) used to create weights are defined in "
                        "the '__main__' namespace and have been saved as: "
                        f"{saved_files_names}. These files "
                        "must be imported before loading the forecaster.\n"
                        "Visit the documentation for more information: "
                        "https://skforecast.org/latest/user_guides/save-load-forecaster.html"
                        "#forecaster-with-custom-features",
                        SaveLoadSkforecastWarning
                    )
                if main_callables_not_exportable:
                    callables_names = ', '.join(
                        repr(getattr(f, '__name__', type(f).__name__))
                        for f in main_callables_not_exportable
                    )
                    warnings.warn(
                        "Custom callable(s) used to create weights are defined in "
                        "the '__main__' namespace but cannot be saved as .py files "
                        "(lambda functions, callable objects or functions whose "
                        "source code is not available, e.g. defined in the Python "
                        f"console): {callables_names}. "
                        "Define them as named functions, or save the forecaster "
                        "with backend='cloudpickle', which stores them in the file.",
                        SaveLoadSkforecastWarning
                    )
            elif main_funs or main_callables_not_exportable:
                warnings.warn(
                    "Custom function(s) used to create weights are defined in "
                    "the '__main__' namespace and have not been saved. To save "
                    "them automatically, set `save_custom_functions=True`. "
                    "Otherwise, ensure they are importable before loading the "
                    "forecaster.",
                    SaveLoadSkforecastWarning
                )

        if hasattr(forecaster, 'window_features') and forecaster.window_features is not None:
            skforecast_classes = {'RollingFeatures', 'RollingFeaturesClassification'}
            custom_classes = set(forecaster.window_features_class_names) - skforecast_classes
            if custom_classes:
                warnings.warn(
                    "The Forecaster includes custom user-defined classes in the "
                    "`window_features` argument. These classes are not saved automatically "
                    "when saving the Forecaster. Please ensure you save these classes "
                    "manually and import them before loading the Forecaster.\n"
                    "    Custom classes: " + ', '.join(custom_classes) + "\n"
                    "Visit the documentation for more information: "
                    "https://skforecast.org/latest/user_guides/save-load-forecaster.html"
                    "#forecaster-with-custom-features",
                    SaveLoadSkforecastWarning
                )

    if verbose:
        forecaster.summary()


def _add_note_pandas_3_file(
    exc: Exception,
    file_name: str
) -> None:
    """
    Add a note to an error raised while loading a forecaster with pandas 2,
    in case the file was saved with pandas 3. Some pandas objects saved with
    pandas 3 cannot be rebuilt with pandas 2, which then fails with errors
    that do not tell the reason (an empty `AssertionError`, a `TypeError` of
    `StringDtype`...).

    Parameters
    ----------
    exc : Exception
        Error raised while loading the file.
    file_name : str
        Name of the file.

    Returns
    -------
    None

    """

    if not _pandas_compat.PANDAS_GE_3:
        exc.add_note(
            f"If '{file_name}' was saved with pandas 3, it cannot be loaded with "
            f"pandas {pd.__version__}. A forecaster saved with pandas 3 can be "
            f"loaded with pandas 3, or with pandas 2.3 if it was saved with "
            f"backend='skops'."
        )


def _add_note_pytz_not_installed(
    exc: ModuleNotFoundError,
    file_name: str
) -> None:
    """
    Add a note to the error raised while loading a forecaster when the file
    needs `pytz` and it is not installed. pandas 2 stores some time zones as
    `pytz` objects (named time zones such as 'Europe/Madrid', and dates with
    a time zone read from Arrow or Parquet), and pandas 3 does not install
    `pytz`, so a file saved with pandas 2 with joblib, pickle or cloudpickle
    may not load in an environment with pandas 3.

    Parameters
    ----------
    exc : ModuleNotFoundError
        Error raised while loading the file.
    file_name : str
        Name of the file.

    Returns
    -------
    None

    """

    if exc.name == 'pytz':
        exc.add_note(
            f"'{file_name}' needs `pytz`, which is not installed. pandas 2 "
            f"stores some time zones as `pytz` objects (for example, "
            f"'Europe/Madrid'), and pandas 3 does not install `pytz`. Install "
            f"it to load the file: pip install pytz"
        )


@manage_warnings
def load_forecaster(
    file_name: str,
    backend: str | None = None,
    trusted: bool | list[str] | None = None,
    verbose: bool = True,
    suppress_warnings: bool = False
) -> object:
    """
    Load forecaster model from disk. If the forecaster was saved with
    custom user-defined classes as window features or custom functions
    to create weights, these objects must be available in the environment
    where the forecaster is going to be loaded.

    Parameters
    ----------
    file_name : str
        Object file name.
    backend : str, None, default None
        Serialization backend used to load the forecaster. When `None`, the
        backend is inferred from the file extension:

        - `.joblib` : `'joblib'`
        - `.pkl` or `.pickle` : `'pickle'`
        - `.cloudpickle` : `'cloudpickle'`
        - `.skops` : `'skops'`

        Loading a file saved with joblib, pickle or cloudpickle runs code
        stored in the file, so only load these files if you trust their source.
        Loading a file saved with skops does not, unless a type that allows it
        is trusted (see `trusted`). To load a file from another source, pass
        `backend='skops'`, so that a file with another extension is not loaded
        with pickle.
    trusted : bool, list, None, default None
        Types that skops is allowed to build when loading the file, besides the
        types that skops trusts by default (e.g. Python and numpy types and
        scikit-learn estimators). Only used when `backend='skops'`: with any
        other backend, passing it raises an error.

        - If `None` or `False`, no other type is trusted. Since all skforecast
        forecasters contain other types, loading raises an
        `UntrustedTypesFoundException` that lists them.
        - If `True`, trust the types of a skforecast forecaster: skforecast
        classes, pandas types (indexes, Series, DataFrame, the dtypes of the
        exogenous variables and the offsets of the frequency), `numpy.dtype`,
        numpy aggregation functions (e.g. `np.mean`) and the estimators of
        scikit-learn, LightGBM, XGBoost and CatBoost. Any other type, such as
        a custom function used as `weight_func`, a user-defined window
        features class or an estimator of another library, must be passed in
        a list.
        - If a list of str, trust the types of `True` and the type names in the
        list. Only pass the names of types you have reviewed and trust: a
        trusted function or class can run code when the forecaster is loaded
        or used. `skops.io.get_untrusted_types(file=file_name)` lists the
        names of the types in the file.

        The estimator libraries load their own internal data (e.g. the trees of
        a model) without checking that they are consistent, so only load files
        from sources you trust, also with skops.

        **New in version 0.23.0**

        **Changed in version 0.28.0:** `trusted=True` only trusts the types of a
        skforecast forecaster, the names of a list are trusted in addition to
        them, and passing `trusted` with a backend other than `'skops'` raises
        an error.
    verbose : bool, default True
        Print summary about the forecaster loaded.
    suppress_warnings : bool, default False
        If `True`, skforecast warnings will be suppressed. See
        skforecast.exceptions.warn_skforecast_categories for more information.

    Returns
    -------
    forecaster : Forecaster
        Forecaster created with skforecast library.

    """

    backend_inferred = backend is None
    if backend is None:
        suffix = Path(file_name).suffix.lower()
        if suffix not in _EXTENSION_BACKENDS:
            raise ValueError(
                f"Cannot infer backend from file extension '{suffix}'. "
                f"Recognized extensions: "
                f"{', '.join(repr(e) for e in sorted(_EXTENSION_BACKENDS))}. "
                f"Provide the `backend` argument explicitly."
            )
        backend = _EXTENSION_BACKENDS[suffix]
    elif backend not in _BACKEND_EXTENSIONS:
        raise ValueError(
            f"Invalid `backend` argument: '{backend}'. Valid options are: "
            f"{', '.join(repr(b) for b in sorted(_BACKEND_EXTENSIONS))}."
        )

    if trusted is not None:
        if backend != 'skops':
            inferred = " (inferred from the file extension)" if backend_inferred else ""
            raise ValueError(
                f"`trusted` is only used with backend='skops', but the backend "
                f"of '{file_name}' is '{backend}'{inferred}. Loading a file saved "
                f"with joblib, pickle or cloudpickle runs code stored in the file, "
                f"so only load it if you trust its source. Remove the `trusted` "
                f"argument, or load a file saved with backend='skops'."
            )
        if not (
            isinstance(trusted, bool)
            or (isinstance(trusted, list) and all(isinstance(t, str) for t in trusted))
        ):
            raise TypeError(
                f"`trusted` must be a bool or a list of str (type names). "
                f"Got {type(trusted).__name__}."
            )

    if backend == 'cloudpickle':
        try:
            # Needed to unpickle cloudpickle files.
            import cloudpickle  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "'cloudpickle' is required for backend='cloudpickle' but is not "
                "installed. Install it with: pip install cloudpickle"
            ) from exc

    if backend in ('joblib', 'pickle', 'cloudpickle'):
        try:
            if backend == 'joblib':
                forecaster = joblib.load(filename=Path(file_name))
            else:
                with open(file_name, 'rb') as file:
                    forecaster = pickle.load(file)
        except (AssertionError, NotImplementedError, TypeError) as exc:
            _add_note_pandas_3_file(exc=exc, file_name=file_name)
            raise
        except ModuleNotFoundError as exc:
            _add_note_pytz_not_installed(exc=exc, file_name=file_name)
            raise
        _check_loaded_forecaster(forecaster=forecaster, file_name=file_name)
    elif backend == 'skops':
        skops_io = _import_skops_io()
        from skops.io.exceptions import UntrustedTypesFoundException
        # NOTE: skops only builds the types it trusts by default and those passed
        # in its `trusted` argument. `trusted=True` trusts the types of the file
        # that are types of a skforecast forecaster, and a list trusts its names
        # in addition to them. The types are read from the file without building
        # anything. The attributes decomposed into plain types by
        # `save_forecaster` are rebuilt after checking the loaded object.
        file_types = _read_skops_file_types(file_name)
        untrusted_types = skops_io.get_untrusted_types(file=file_name)
        forecaster_types = [
            type_name for type_name in untrusted_types
            if _is_skops_forecaster_type(type_name, file_types.get(type_name, set()))
        ]
        other_types = [
            type_name for type_name in untrusted_types
            if type_name not in forecaster_types
        ]
        if trusted is None or trusted is False:
            trusted_types = []
        elif trusted is True:
            trusted_types = forecaster_types
        else:
            trusted_types = forecaster_types + trusted
        _check_skops_constructors(
            file_name=file_name,
            file_types=file_types,
            types_not_trusted=set(untrusted_types) - set(trusted_types),
        )
        try:
            forecaster = skops_io.load(file=file_name, trusted=trusted_types)
        except UntrustedTypesFoundException as exc:
            if trusted is None or trusted is False:
                message = (
                    "skops does not load these types unless you trust them. Use "
                    "`trusted=True` to trust the types of a skforecast forecaster: "
                    "skforecast, pandas and numpy types, and the estimators of "
                    "scikit-learn, LightGBM, XGBoost and CatBoost."
                )
                if other_types:
                    message += (
                        f" The file also contains other types, which `trusted=True` "
                        f"does not trust: {other_types}. Review them and, only if "
                        f"you trust them, pass them in a list: `trusted=[...]`."
                    )
            else:
                message = (
                    "These types are not types of a skforecast forecaster (e.g. "
                    "custom functions or classes, or estimators of other "
                    "libraries). Review them and, only if you trust them, pass "
                    "them in a list: `trusted=[...]`. A trusted function or class "
                    "can run code when the forecaster is loaded or used."
                )
            exc.args = (f"{exc.args[0]}\n{message}",)
            raise
        except (AssertionError, NotImplementedError, TypeError) as exc:
            _add_note_pandas_3_file(exc=exc, file_name=file_name)
            raise
        _check_loaded_forecaster(forecaster=forecaster, file_name=file_name)
        try:
            _skops_reconstruct_forecaster(forecaster)
        except (AssertionError, NotImplementedError, TypeError) as exc:
            _add_note_pandas_3_file(exc=exc, file_name=file_name)
            raise

    forecaster_v = forecaster.skforecast_version

    if forecaster_v != __version__:
        warnings.warn(
            f"The skforecast version installed in the environment differs "
            f"from the version used to create the forecaster.\n"
            f"    Installed Version  : {__version__}\n"
            f"    Forecaster Version : {forecaster_v}\n"
            f"This may create incompatibilities when using the library.",
            SkforecastVersionWarning
        )

    if verbose:
        # NOTE: The method of the class is called, not an attribute of the
        # loaded object with the same name.
        type(forecaster).summary(forecaster)

    return forecaster
