################################################################################
#                         skforecast.foundation._utils                         #
#                                                                              #
# This work by skforecast team is licensed under the BSD 3-Clause License.     #
################################################################################


from __future__ import annotations
from typing import Any, Callable
import importlib.metadata
import pathlib
import re
import warnings
import numpy as np
import pandas as pd
from packaging.requirements import Requirement
from packaging.version import InvalidVersion, Version
from ..utils import check_preprocess_series
from ..exceptions import LicenseWarning, MissingValuesWarning


def _validate_positive_int(name: str, value: Any) -> None:
    """
    Validate that a parameter is a positive integer.

    Parameters
    ----------
    name : str
        Parameter name, used in the raised error message.
    value : Any
        Value to validate.

    Returns
    -------
    None

    """

    if not isinstance(value, int) or value < 1:
        raise ValueError(f"`{name}` must be a positive integer. Got {value!r}.")


def _validate_model_id_prefix(model_id: str, prefix: str, adapter_name: str) -> None:
    """
    Validate that `model_id` starts with the prefix served by an adapter.

    Parameters
    ----------
    model_id : str
        HuggingFace model ID to validate.
    prefix : str
        Prefix the adapter serves, e.g. `"google/timesfm-2.5"`.
    adapter_name : str
        Adapter class name, used in the raised error message.

    Returns
    -------
    None

    """

    if not isinstance(model_id, str) or not model_id.startswith(prefix):
        raise ValueError(
            f"`model_id` must start with {prefix!r} for {adapter_name}. "
            f"Got {model_id!r}."
        )


def _validate_reserved_kwargs(
    kwargs_name: str,
    kwargs: dict[str, Any],
    reserved: frozenset[str],
    adapter_name: str,
) -> None:
    """
    Validate that a dictionary of keyword arguments does not include keys that
    an adapter manages itself.

    Parameters
    ----------
    kwargs_name : str
        Name of the adapter parameter that holds the keyword arguments, e.g.
        `"predict_kwargs"`. Used in the raised error message.
    kwargs : dict
        Keyword arguments to validate.
    reserved : frozenset
        Keys managed by the adapter.
    adapter_name : str
        Adapter class name, used in the raised error message.

    Returns
    -------
    None

    """

    found = reserved & set(kwargs)
    if found:
        raise ValueError(
            f"`{kwargs_name}` cannot include {sorted(found)}. These arguments are "
            f"managed internally by {adapter_name}."
        )


def _get_backend_version(package: str) -> Version | None:
    """
    Return the installed version of a backend package.

    Parameters
    ----------
    package : str
        Name of the distribution, e.g. `"chronos-forecasting"`.

    Returns
    -------
    version : Version, None
        Installed version. `None` if it cannot be read or parsed: no package
        metadata, or a version that does not follow PEP 440.

    """

    try:
        # Called through the module, so that tests can replace it with
        # monkeypatch. Metadata without a `Version` field gives `None` (a
        # `KeyError` in future versions of Python).
        return Version(importlib.metadata.version(package) or "")
    except (importlib.metadata.PackageNotFoundError, KeyError, InvalidVersion):
        return None


def _check_backend_version(adapter_cls: type) -> None:
    """
    Check that the installed backend of an adapter satisfies the version
    specifier declared in its `backend_package` attribute.

    Parameters
    ----------
    adapter_cls : type
        Adapter class. Its `backend_package` must be a PEP 508 requirement,
        e.g. `"tfc-t0[torch]>=0.6"`; its name is used in the error message.

    Returns
    -------
    None

    Notes
    -----
    Called by the adapters after importing the backend and before loading the
    weights. An `ImportError` with the upgrade command is raised when the
    installed version does not satisfy the specifier (also an upper bound, if
    one is declared).

    Pre-releases, development releases, post-releases and local versions are
    compared by their release number (`0.6.0rc1`, `0.6.0.dev1` and `0.6.0+cpu`
    satisfy `>=0.6`), so a pre-release of the minimum is accepted.

    The check is skipped when `backend_package` has no specifier (e.g.
    `"chronos-forecasting"` or a `name @ git+https://...` requirement), and
    when the installed version cannot be read or parsed (no package metadata,
    or a version that does not follow PEP 440): the import of the backend has
    already succeeded, so the backend is not rejected without evidence.

    """

    requirement = Requirement(adapter_cls.backend_package)
    if not requirement.specifier:
        return

    installed = _get_backend_version(requirement.name)
    if installed is None:
        return

    if not requirement.specifier.contains(installed.base_version):
        raise ImportError(
            f"{adapter_cls.__name__} requires "
            f"`{requirement.name}{requirement.specifier}`, but "
            f"{requirement.name} {installed} is installed. Upgrade with "
            f'`pip install -U "{adapter_cls.backend_package}"`.'
        )


def _validate_supported_quantiles(
    quantiles: list[float] | tuple[float, ...] | None,
    supported_quantiles: list[float],
    model_name: str,
    tol: float = 1e-9,
) -> list[float] | None:
    """
    Validate that every requested quantile level is one of the fixed levels
    supported by a backend.

    Parameters
    ----------
    quantiles : list, tuple, None
        Requested quantile levels. `None` means point forecast.
    supported_quantiles : list
        Fixed levels supported by the backend, e.g. the adapter's
        `supported_quantiles`.
    model_name : str
        Backend name used in the raised error message, e.g. `"TimesFM"`.
    tol : float, default 1e-9
        Maximum absolute difference for a requested level to be considered
        equal to a supported one.

    Returns
    -------
    quantile_list : list, None
        `list(quantiles)`, or `None` if `quantiles` is `None`.

    """

    if quantiles is None:
        return None

    quantile_list = list(quantiles)
    for q in quantile_list:
        if not any(
            abs(q - supported_quantile) < tol
            for supported_quantile in supported_quantiles
        ):
            raise ValueError(
                f"{model_name} only supports quantile levels "
                f"{supported_quantiles}. Got {q!r}. "
                f"Quantile interpolation is not supported."
            )

    return quantile_list


def _match_quantile_indices(
    quantile_grid: list[float],
    quantiles: list[float],
    tol: float = 1e-6,
) -> list[int]:
    """
    Map requested quantile levels to column indices in `quantile_grid`.

    Parameters
    ----------
    quantile_grid : list of float
        Quantile levels corresponding to the columns of the model's
        quantile output, in order (e.g. the quantile grid of the loaded
        checkpoint).
    quantiles : list of float
        Requested quantile levels.
    tol : float, default 1e-6
        Maximum allowed absolute difference between a requested
        quantile and its nearest match in `quantile_grid`.

    Returns
    -------
    indices : list of int
        Column index in `quantile_grid` for each entry in
        `quantiles`, in the same order.

    Notes
    -----
    A `ValueError` is raised if a requested quantile has no match
    within `tol`. Matching against the model's own quantile grid
    (synced from the loaded checkpoint) rather than a fixed formula
    keeps the mapping correct even if a checkpoint ships a different
    quantile grid.

    """

    indices = []
    for q in quantiles:
        diffs = [abs(g - q) for g in quantile_grid]
        best_idx = diffs.index(min(diffs))
        if diffs[best_idx] > tol:
            raise ValueError(
                f"Quantile {q} not found in the model's quantile grid "
                f"{quantile_grid} (tolerance {tol})."
            )
        indices.append(best_idx)

    return indices


# Extensions of checkpoint files: a `model` string that ends with one of them
# is a local path, never a Hugging Face repository id.
_WEIGHTS_FILE_EXTENSIONS = (".bin", ".ckpt", ".pt", ".pth", ".safetensors")


def _looks_like_local_path(model: str | pathlib.PurePath) -> bool:
    """
    Check if a location of the weights passed in `model` that does not exist
    locally was meant as a local path, as opposed to a Hugging Face
    repository id.

    Parameters
    ----------
    model : str, pathlib.PurePath
        Location of the weights passed in `model`, as given by the user. It
        does not exist locally.

    Returns
    -------
    looks_local : bool
        `False` only for a string of the form `'owner/name'` (letters,
        digits, `-`, `_` and `.` on each side) that does not start with `.`
        and does not end with the extension of a checkpoint file.

    """

    if isinstance(model, pathlib.PurePath):
        return True

    return (
        # './name' and '../name' have the form of a repository id.
        model.startswith(".")
        # Not 'owner/name': absolute paths, drive letters, backslashes, '~',
        # nested folders and bare names.
        or re.fullmatch(r"[\w.-]+/[\w.-]+", model) is None
        # 'owner/model.pt' has the form of a repository id.
        or model.lower().endswith(_WEIGHTS_FILE_EXTENSIONS)
    )


def _is_local_path(model_path: str) -> bool:
    """
    Check if the location of the weights stored by an adapter is a local
    path, as opposed to a Hugging Face repository id.

    Local paths are stored as absolute paths. Both POSIX and Windows absolute
    paths are recognized on every operating system, so that a forecaster
    saved on another operating system still reports a missing local path
    instead of passing it to the backend as a repository. It is only valid
    for the location already stored by `_AdapterBase._set_model` (a relative
    path such as `'./weights'` is not recognized): use
    `_looks_like_local_path` for the location given by the user.

    Parameters
    ----------
    model_path : str
        Location of the weights passed in `model`.

    Returns
    -------
    is_local : bool
        `True` if `model_path` is an absolute local path.

    """

    return (
        pathlib.PurePosixPath(model_path).is_absolute()
        or pathlib.PureWindowsPath(model_path).is_absolute()
    )


def _apply_set_params(
    instance: Any,
    params: dict[str, Any],
    *,
    validate: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    resets: tuple[tuple[set[str], Callable[[], None]], ...] = (),
) -> Any:
    """
    Shared `set_params` skeleton for the foundation-model adapters.

    Rejects keys not present in `instance.get_params()`, validates and
    normalizes the values through the adapter-provided `validate` callback,
    applies only the values that actually change, and invalidates the cached
    artifacts whose trigger keys changed. Value validation is left to each
    adapter (via `validate`) because it is model specific; only the mechanical
    key check, compare-and-reset, and assignment are shared here. Before
    anything is set, the changed parameters are passed to
    `instance._update_model_path`, which applies them to the location of the
    weights passed in `model` (see `_AdapterBase`).

    Parameters
    ----------
    instance : _AdapterBase
        The adapter whose parameters are being set. Its `get_params` keys
        define the set of valid parameters.
    params : dict
        Parameters to set.
    validate : callable, default None
        Callback that receives the parameters (already checked for unknown
        keys) and returns them validated and normalized, raising `ValueError`
        on invalid values. If `None`, the parameters are applied verbatim.
    resets : tuple of (set, callable), default ()
        Each entry pairs a set of trigger keys with a reset callback. A
        callback is invoked once when at least one of its trigger keys is
        among the parameters that actually changed.

    Returns
    -------
    instance : object
        The same adapter, to allow chaining.

    """

    valid = set(instance.get_params())
    invalid = set(params) - valid
    if invalid:
        raise ValueError(
            f"Invalid parameter(s) for {type(instance).__name__}: {sorted(invalid)}. "
            f"Valid parameters are: {sorted(valid)}."
        )

    if validate is not None:
        params = validate(params)

    changed = {
        key: value
        for key, value in params.items()
        if getattr(instance, key) != value
    }
    if changed:
        instance._update_model_path(changed)
        for trigger_keys, reset in resets:
            if changed.keys() & trigger_keys:
                reset()
        for key, value in changed.items():
            setattr(instance, key, value)

    return instance


def _tensor_to_numpy(values: Any) -> np.ndarray:
    """
    Detach a torch tensor to a numpy array, preserving its native dtype.

    Parameters
    ----------
    values : array-like
        Model output, either a numpy array or a torch tensor.

    Returns
    -------
    array : numpy ndarray
        Numpy array. Torch tensors are detached, moved to CPU, and
        converted, keeping their native dtype.

    """

    if hasattr(values, "detach"):
        return values.detach().cpu().numpy()

    return np.asarray(values)


# License of the weights served by every registered `model_id` prefix, as
# `(license, license_url, commercial_use_restricted, warning_name)`:
#
# - `license`: SPDX identifier, or the `license_name` of the HuggingFace model
#   card when the license is not a standard one.
# - `license_url`: link to the license file. `None` for standard licenses,
#   whose link is the model card of the repository the weights come from
#   (see `_get_license_url`), so it follows the `model_id`.
# - `warning_name`: descriptive name shown by `LicenseWarning`. `None` when
#   the license does not restrict commercial use, so no warning is raised.
#
# Every prefix in `_ADAPTER_REGISTRY` must be covered by an entry (checked by
# the tests), so adding an adapter forces an explicit decision about its
# license. The entries are compared with the HuggingFace model cards by
# `tools/check_foundation_models_metadata.py`, which runs on a schedule in CI
# because a provider can change its terms, or a backend switch to newer
# weights, at any time. A `model_id` not covered here is not known to carry a
# commercial-use restriction, it does not mean the license has been confirmed
# permissive.
_MODEL_LICENSES: dict[str, tuple[str, str | None, bool, str | None]] = {
    "amazon/chronos-2": (
        "Apache-2.0",
        None,
        False,
        None,
    ),
    "autogluon/chronos-2": (
        "Apache-2.0",
        None,
        False,
        None,
    ),
    "amazon/chronos-3": (
        "Apache-2.0",
        None,
        False,
        None,
    ),
    "google/timesfm-2.5": (
        "Apache-2.0",
        None,
        False,
        None,
    ),
    "google/timesfm-3.0": (
        "timesfm-non-commercial-license-v1.0",
        "https://huggingface.co/google/timesfm-3.0-pytorch/blob/main/LICENSE",
        True,
        "TimesFM Non-Commercial License v1.0",
    ),
    "NX-AI/TiRex-2": (
        "Apache-2.0",
        None,
        False,
        None,
    ),
    "Salesforce/moirai": (
        "CC-BY-NC-4.0",
        None,
        True,
        "CC-BY-NC-4.0",
    ),
    "soda-inria/tabicl": (
        "BSD-3-Clause",
        None,
        False,
        None,
    ),
    # License of the TabPFN-3.5 weights, the version pinned by
    # tabpfn-time-series 1.3. See `TabPFNAdapter.weights_repo_id`.
    "priorlabs/tabpfn": (
        "tabpfn-3-5-license-v1.0",
        "https://huggingface.co/Prior-Labs/tabpfn_3_5/blob/main/LICENSE",
        True,
        "TabPFN-3.5 License v1.0 (non-commercial without an enterprise license)",
    ),
    "theforecastingcompany/t0": (
        "Apache-2.0",
        None,
        False,
        None,
    ),
    "Synthefy/Nori": (
        "Apache-2.0",
        None,
        False,
        None,
    ),
    "taharnbl/TS-ICL": (
        "tsicl-v1-license-v1.0",
        "https://huggingface.co/taharnbl/TS-ICL/blob/main/LICENSE",
        True,
        "tsicl-v1-license-v1.0 (non-commercial)",
    ),
    # The model cards declare `license: other` with no `license_name`, and
    # the four checkpoints publish the same LICENSE file.
    "mistralai/Timestral": (
        "other",
        "https://huggingface.co/mistralai/Timestral-209M/blob/main/LICENSE",
        True,
        "Timestral Modified MIT License (no rights for companies with a monthly "
        "revenue above USD 20 million)",
    ),
    # The two checkpoints publish the same LICENSE file.
    "h2oai/timeh2o": (
        "h2o-model-non-commercial-licence-v1.0",
        "https://huggingface.co/h2oai/timeh2o-v1/blob/main/LICENSE",
        True,
        "H2O Model Non-Commercial Licence v1.0 (non-commercial and "
        "non-production use only)",
    ),
    "yhatlabs/ChakraTS": (
        "chakra-nc-1.0",
        "https://huggingface.co/yhatlabs/ChakraTS-OS-10M/blob/main/LICENSE.md",
        True,
        "Chakra Non-Commercial Model License v1.0",
    ),
    "ContinuousIntelligence/ci-proto": (
        "ci-proto-licence",
        "https://huggingface.co/ContinuousIntelligence/ci-proto/blob/main/LICENCE",
        False,
        None,
    ),
}


def _get_model_license(
    model_id: str
) -> tuple[str, str | None, bool, str | None] | None:
    """
    Return the license registered for the weights of `model_id`, if any.

    Looks up `model_id` in `_MODEL_LICENSES` using longest-prefix matching.

    Parameters
    ----------
    model_id : str
        Model ID to look up.

    Returns
    -------
    license_info : tuple, None
        Tuple `(license, license_url, commercial_use_restricted,
        warning_name)`, or `None` when no registered prefix matches
        `model_id`.

    """

    best_prefix = None
    for prefix in _MODEL_LICENSES:
        if model_id.startswith(prefix):
            if best_prefix is None or len(prefix) > len(best_prefix):
                best_prefix = prefix

    if best_prefix is None:
        return None

    return _MODEL_LICENSES[best_prefix]


def _get_license_url(license_url: str | None, weights_repo_id: str) -> str:
    """
    Return the link to the terms of a registered license.

    Parameters
    ----------
    license_url : str, None
        Link registered in `_MODEL_LICENSES`. `None` for standard licenses.
    weights_repo_id : str
        Hugging Face repository the weights are downloaded from.

    Returns
    -------
    license_url : str
        `license_url` when it is registered, otherwise the model card of
        `weights_repo_id`.

    """

    if license_url is None:
        license_url = f"https://huggingface.co/{weights_repo_id}"

    return license_url


def _warn_if_non_commercial(model_id: str) -> None:
    """
    Warn when `model_id` matches a prefix known to carry a non-commercial
    license.

    Looks up `model_id` with `_get_model_license`. Model ids whose registered
    license does not restrict commercial use, or that do not match any
    registered prefix, do not raise a warning; the latter only means the id
    is not in the registry, it does not confirm that the license permits
    commercial use.

    Parameters
    ----------
    model_id : str
        Model ID whose weights are about to be loaded.

    Returns
    -------
    None

    """

    license_info = _get_model_license(model_id)
    if license_info is None or not license_info[2]:
        return

    _, license_url, _, license_name = license_info
    # The licenses that restrict commercial use and have no registered link
    # belong to backends that download the weights from `model_id`.
    license_url = _get_license_url(license_url, weights_repo_id=model_id)
    warnings.warn(
        f"The weights for '{model_id}' are released under {license_name}. "
        "Review the license terms before commercial or production use. "
        f"See {license_url}.",
        category=LicenseWarning,
        stacklevel=3,
    )


def check_preprocess_series_foundation(
    series: pd.Series | pd.DataFrame | dict[str, pd.Series],
) -> tuple[dict[str, pd.Series], dict[str, pd.Index]]:
    """
    Normalize and validate any supported series format to
    `dict[str, pandas Series]`.

    A `pandas Series` is wrapped in a one-element dict keyed by its
    `.name` (defaulting to `'y'`) before being passed to
    `check_preprocess_series`. All other types are forwarded
    directly.

    Parameters
    ----------
    series : pandas Series, pandas DataFrame, dict
        Input to normalize and validate.

    Returns
    -------
    series_dict : dict
        Normalized and validated series.
    series_indexes : dict
        Index of each series.
    
    """

    if isinstance(series, pd.Series):
        series_name = series.name if series.name is not None else 'y'
        series = {series_name: series.rename(series_name)}

    return check_preprocess_series(series)


def _extract_exog_columns(
    data: pd.DataFrame | pd.Series | None
) -> set:
    """
    Return the set of column names of an exog entry.

    Parameters
    ----------
    data : pandas DataFrame, pandas Series, None
        Exogenous variables of one series. A `pandas Series` contributes its
        `.name`; `None` contributes no columns.

    Returns
    -------
    columns : set
        Column names.

    """

    if data is None:
        return set()
    if isinstance(data, pd.Series):
        return {data.name}

    return set(data.columns)


def get_exog_signature(
    context_exog: pd.DataFrame | pd.Series | None,
    exog: pd.DataFrame | pd.Series | None,
) -> tuple[tuple, tuple]:
    """
    Return the covariate signature `(past_only_cols, fut_cols)` of one
    series.

    Parameters
    ----------
    context_exog : pandas DataFrame, pandas Series, None
        Historical exogenous variables aligned to the context of the series.
    exog : pandas DataFrame, pandas Series, None
        Future-known exogenous variables covering the forecast horizon of
        the series.

    Returns
    -------
    past_only_cols : tuple
        Columns present only in `context_exog`, sorted.
    fut_cols : tuple
        Columns present in `exog`, sorted.

    Notes
    -----
    Both tuples are sorted so that series with the same columns produce the
    same, hashable signature regardless of column order, and so that adapters
    build their covariate arrays in the same column order for every series of
    a group. `((), ())` means the series has no covariates.

    """

    ctx_cols = _extract_exog_columns(context_exog)
    fut_cols = _extract_exog_columns(exog)

    return (
        tuple(sorted(ctx_cols - fut_cols, key=str)),
        tuple(sorted(fut_cols, key=str)),
    )


def group_series_by_exog_signature(
    series_names_in: list[str],
    context_exog: dict[str, pd.DataFrame | pd.Series | None] | None,
    exog: dict[str, pd.DataFrame | pd.Series | None] | None,
) -> list[list[str]]:
    """
    Group series that share the same covariate signature.

    Parameters
    ----------
    series_names_in : list
        Names of the series, in the order they will be predicted.
    context_exog : dict, None
        Per-series historical exogenous variables. Missing keys or `None`
        values mean the series has no historical exog.
    exog : dict, None
        Per-series future exogenous variables. Missing keys or `None` values
        mean the series has no future exog.

    Returns
    -------
    series_groups : list
        One list of series names per distinct signature, as returned by
        `get_exog_signature`. Groups appear in the order their first series
        appears in `series_names_in`; within a group, names keep the order of
        `series_names_in`.

    """

    groups: dict[tuple[tuple, tuple], list[str]] = {}
    for series_name in series_names_in:
        signature = get_exog_signature(
            context_exog = (
                context_exog.get(series_name) if context_exog is not None else None
            ),
            exog         = exog.get(series_name) if exog is not None else None,
        )
        groups.setdefault(signature, []).append(series_name)

    return list(groups.values())


def align_context_exog(
    context: dict[str, pd.Series],
    context_exog: dict[str, pd.DataFrame | pd.Series | None],
    series_names_in: list[str],
) -> dict[str, pd.DataFrame | None]:
    """
    Align the historical exogenous variables of each series to the index of
    its context.

    Parameters
    ----------
    context : dict
        Per-series context windows.
    context_exog : dict
        Per-series historical exogenous variables. Missing keys or `None`
        values mean the series has no historical exog.
    series_names_in : list
        Series to align. Defines the keys of the output dict.

    Returns
    -------
    context_exog_aligned : dict
        Per-series dict with exactly the keys in `series_names_in`. Each
        non-None value is a pandas DataFrame with the same index as
        `context[series_name]`. Series inputs are coerced to single-column
        DataFrames.

    Notes
    -----
    Rows of `context_exog` outside the context index are dropped. Context
    timestamps missing from `context_exog` are added with NaN and reported
    once with a `MissingValuesWarning`. No columns are ever added or removed.

    """

    context_exog_aligned: dict[str, pd.DataFrame | None] = {}
    nan_filled_series = []
    for series_name in series_names_in:
        series_exog = context_exog.get(series_name)
        if series_exog is None:
            context_exog_aligned[series_name] = None
            continue
        if isinstance(series_exog, pd.Series):
            series_exog = series_exog.to_frame()
        ctx_index = context[series_name].index
        if series_exog.index.equals(ctx_index):
            # Fast path: exog already aligned, no reindex needed.
            context_exog_aligned[series_name] = series_exog
            continue
        if not ctx_index.isin(series_exog.index).all():
            nan_filled_series.append(series_name)
        context_exog_aligned[series_name] = series_exog.reindex(ctx_index)

    if nan_filled_series:
        warnings.warn(
            f"`context_exog` for series {nan_filled_series} has been reindexed "
            f"to match the index of `context`. Missing timestamps were filled "
            f"with NaN.",
            MissingValuesWarning,
            stacklevel=4,
        )

    return context_exog_aligned


def _is_numeric_exog_dtype(dtype: Any) -> bool:
    """
    Return whether a dtype is numeric or boolean. A `category` dtype is
    classified by the dtype of its categories.

    Parameters
    ----------
    dtype : numpy dtype, pandas extension dtype
        Dtype of an exog column.

    Returns
    -------
    is_numeric : bool
        `True` if the dtype is numeric or boolean.

    """

    if isinstance(dtype, np.dtype):
        return dtype.kind in "biufc"
    if isinstance(dtype, pd.CategoricalDtype):
        return _is_numeric_exog_dtype(dtype.categories.dtype)

    return pd.api.types.is_numeric_dtype(dtype) or pd.api.types.is_bool_dtype(dtype)


def _get_non_numeric_exog_dtypes(data: pd.DataFrame | None) -> dict:
    """
    Return the columns of an exog entry that are neither numeric nor boolean,
    with their dtype.

    Parameters
    ----------
    data : pandas DataFrame, None
        Exogenous variables of one series. `None` contributes no columns.

    Returns
    -------
    non_numeric_dtypes : dict
        Dtype of each column that is neither numeric nor boolean, keyed by
        column name. Empty if every column is numeric or boolean.

    """

    non_numeric_dtypes = {}
    if data is not None:
        # NOTE: `dtypes` is read once per DataFrame, since building it takes
        # most of the time of this function, and the column names are only
        # read for the columns found.
        for i, dtype in enumerate(data.dtypes.values):
            if not _is_numeric_exog_dtype(dtype):
                non_numeric_dtypes[data.columns[i]] = dtype

    return non_numeric_dtypes


def align_exog_dtypes(
    context_exog: dict[str, pd.DataFrame | None] | None,
    exog: dict[str, pd.DataFrame | None] | None,
    series_names_in: list[str],
    check_dtypes: bool = False,
) -> tuple[
    dict[str, pd.DataFrame | None] | None,
    dict[str, pd.DataFrame | None] | None,
]:
    """
    Cast to float the boolean columns of the historical and future
    exogenous variables that have become `object` because of missing values
    and, optionally, check that each column is numeric in both or in neither.

    Parameters
    ----------
    context_exog : dict, None
        Per-series historical exogenous variables as returned by
        `align_context_exog`: each value is a pandas DataFrame or `None`.
    exog : dict, None
        Per-series future exogenous variables as returned by
        `FoundationModel._prepare_future_exog`: each value is a pandas
        DataFrame or `None`.
    series_names_in : list
        Series to process.
    check_dtypes : bool, default False
        If `True`, a `ValueError` is raised if a column that is in the
        historical and in the future exog of a series is numeric (or
        boolean) in only one of them, after the cast.

    Returns
    -------
    context_exog : dict, None
        Per-series historical exogenous variables. The same object if no
        column is cast.
    exog : dict, None
        Per-series future exogenous variables. The same object if no column
        is cast.

    Notes
    -----
    A NumPy `bool` column cannot hold missing values: when a timestamp of
    the context or of the forecast horizon is missing from it, the reindex
    that fills the row turns the column into `object` (`True`, `False` and
    NaN), which no adapter reads as numeric. Those columns, and the `object`
    columns with booleans and missing values passed by the user, are cast to
    float64 (1.0, 0.0 and NaN). A column cast in one part of a series
    (history or future) is also cast in the other part if it is boolean
    there, so that both have the same dtype: adapters that concatenate the
    history and the future of a covariate would otherwise get an `object`
    column, with floats and booleans, and read it as categorical.

    The content of the column decides, not its dtype: `object` columns with
    text, with mixed values or with numbers are left as they are. An `object`
    column with only missing values is cast only if the same column in the
    other part of the series (history or future) is numeric or boolean:
    otherwise it may be a text column without values in that series, which
    must keep the dtype it has in the other series. The input objects are
    not modified.

    Adapters decide column by column, from its dtype, whether a covariate is
    numeric or categorical, and they use its history and its future as a
    single variable. With `check_dtypes=True`, a column that is numeric (or
    boolean) in only one of the two raises a `ValueError` that lists the
    columns of the first 5 series and the number of remaining series: the
    backend would otherwise fail with an unrelated error or, worse, return
    a forecast that ignores the covariate. A `category` column counts as
    numeric if its categories are. The check reuses the dtypes read for the
    cast, so it adds almost no time.

    """

    exog_parts = [context_exog, exog]
    is_copied = [False, False]
    dtype_mismatch_by_series: dict[str, dict] = {}
    for series_name in series_names_in:
        frames = [
            part.get(series_name) if part is not None else None
            for part in exog_parts
        ]
        non_numeric_dtypes = [
            _get_non_numeric_exog_dtypes(frame) for frame in frames
        ]
        if not non_numeric_dtypes[0] and not non_numeric_dtypes[1]:
            continue

        object_kinds = [
            {
                col: pd.api.types.infer_dtype(frame[col].to_numpy(), skipna=True)
                for col, dtype in dtypes.items()
                if pd.api.types.is_object_dtype(dtype)
            }
            for frame, dtypes in zip(frames, non_numeric_dtypes)
        ]
        cols_to_cast = [
            [
                col
                for col, kind in object_kinds[i].items()
                if kind == "boolean"
                or (
                    kind == "empty"
                    and frames[1 - i] is not None
                    and col in frames[1 - i].columns
                    and (
                        col not in non_numeric_dtypes[1 - i]
                        or object_kinds[1 - i].get(col) == "boolean"
                    )
                )
            ]
            for i in (0, 1)
        ]
        # A column cast in one part is also cast in the other part if it is
        # boolean there, so that its history and its future share the dtype:
        # an adapter that concatenates both would otherwise get an `object`
        # column (float and bool) and read it as categorical.
        for i in (0, 1):
            other_frame = frames[1 - i]
            if other_frame is not None:
                cols_to_cast[1 - i] += [
                    col
                    for col in cols_to_cast[i]
                    if col not in cols_to_cast[1 - i]
                    and col in other_frame.columns
                    and pd.api.types.is_bool_dtype(other_frame[col].dtype)
                ]
        for i in (0, 1):
            if cols_to_cast[i]:
                # NOTE: A shallow copy shares the other columns with the
                # input, and the cast columns are replaced, not modified.
                frame = frames[i].copy(deep=False)
                for col in cols_to_cast[i]:
                    frame[col] = frame[col].to_numpy(
                        dtype=np.float64, na_value=np.nan
                    )
                    non_numeric_dtypes[i].pop(col, None)
                if not is_copied[i]:
                    exog_parts[i] = dict(exog_parts[i])
                    is_copied[i] = True
                exog_parts[i][series_name] = frames[i] = frame

        if check_dtypes and frames[0] is not None and frames[1] is not None:
            # Columns of both parts that are numeric in only one of them
            mismatched_cols = [
                col
                for col in non_numeric_dtypes[0].keys() ^ non_numeric_dtypes[1].keys()
                if col in frames[0].columns and col in frames[1].columns
            ]
            if mismatched_cols:
                dtype_mismatch_by_series[series_name] = {
                    col: (str(frames[0][col].dtype), str(frames[1][col].dtype))
                    for col in sorted(mismatched_cols, key=str)
                }

    if dtype_mismatch_by_series:
        # NOTE: Only the first series are listed, so that the message stays
        # readable when many series have the same columns.
        max_series = 5
        n_more = len(dtype_mismatch_by_series) - max_series
        series_repr = str(dict(list(dtype_mismatch_by_series.items())[:max_series]))
        if n_more > 0:
            series_repr += f" and {n_more} more"
        raise ValueError(
            f"`exog` columns must be numeric (or boolean) both in the "
            f"historical exog and in the future `exog` of a series, or in "
            f"neither. Columns with (historical dtype, future dtype) per "
            f"series: {series_repr}."
        )

    return exog_parts[0], exog_parts[1]


def drop_past_only_exog(
    context_exog: dict[str, pd.DataFrame | None],
    exog: dict[str, pd.DataFrame | pd.Series | None] | None,
    series_names_in: list[str],
) -> dict[str, pd.DataFrame | None]:
    """
    Remove, from the historical exogenous variables of each series, the
    columns that have no future values (past-only covariates).

    Parameters
    ----------
    context_exog : dict
        Per-series historical exogenous variables as returned by
        `align_context_exog`: each value is a pandas DataFrame or `None`.
    exog : dict, None
        Per-series future exogenous variables. Missing keys or `None` values
        mean the series has no future exog, so all its historical columns
        are removed.
    series_names_in : list
        Series to filter. Defines the keys of the output dict.

    Returns
    -------
    context_exog_filtered : dict
        Per-series dict with exactly the keys in `series_names_in`. Each
        value holds only the historical columns that are also in the future
        exog of the series, in their original order, or `None` if no column
        is left.

    Notes
    -----
    `FoundationModel.predict` applies it to adapters that declare
    `supports_past_only_covariates=False`, so that they never receive a
    covariate without future values. The input objects are not modified.

    """

    context_exog_filtered: dict[str, pd.DataFrame | None] = {}
    for series_name in series_names_in:
        series_exog = context_exog.get(series_name)
        if series_exog is None:
            context_exog_filtered[series_name] = None
            continue
        future_cols = _extract_exog_columns(
            exog.get(series_name) if exog is not None else None
        )
        cols_to_keep = [col for col in series_exog.columns if col in future_cols]
        if not cols_to_keep:
            context_exog_filtered[series_name] = None
        elif len(cols_to_keep) == len(series_exog.columns):
            context_exog_filtered[series_name] = series_exog
        else:
            context_exog_filtered[series_name] = series_exog[cols_to_keep]

    return context_exog_filtered


def _check_past_only_exog_type(past_only_exog: Any) -> None:
    """
    Check that `past_only_exog` is a string, a list of strings or `None`.

    Parameters
    ----------
    past_only_exog : Any
        Value to check.

    Returns
    -------
    None

    """

    is_valid = (
        past_only_exog is None
        or isinstance(past_only_exog, str)
        or (
            isinstance(past_only_exog, list)
            and all(isinstance(name, str) for name in past_only_exog)
        )
    )
    if not is_valid:
        raise TypeError(
            f"`past_only_exog` must be a string, a list of strings or None. "
            f"Got {past_only_exog!r}."
        )


def _get_past_only_exog_names(past_only_exog: str | list[str] | None) -> list[str]:
    """
    Return the names declared in `past_only_exog` as a list.

    Parameters
    ----------
    past_only_exog : str, list, None
        Names of the exogenous variables declared as past-only covariates.

    Returns
    -------
    names : list
        Declared names, without duplicates and in their original order.
        Empty if nothing is declared.

    """

    if past_only_exog is None:
        return []
    if isinstance(past_only_exog, str):
        return [past_only_exog]

    return list(dict.fromkeys(past_only_exog))


def check_past_only_exog_names(
    past_only_exog: str | list[str] | None,
    exog: pd.Series | pd.DataFrame | dict[str, pd.Series | pd.DataFrame | None] | None,
) -> None:
    """
    Check that every name declared in `past_only_exog` is a column of the
    historical exogenous variables of at least one series.

    Parameters
    ----------
    past_only_exog : str, list, None
        Names of the exogenous variables declared as past-only covariates.
    exog : pandas Series, pandas DataFrame, dict, None
        Historical exogenous variables, either shared by all series or as a
        dict with the exogenous variables of each series.

    Returns
    -------
    None

    Notes
    -----
    A `ValueError` is raised if a declared name is in the exogenous variables
    of no series, also when `exog` is `None`: a name that matches nothing is
    most likely a typo, and the column it was meant for would be treated as
    known in the future.

    """

    past_only_exog_names = _get_past_only_exog_names(past_only_exog)
    if not past_only_exog_names:
        return

    if isinstance(exog, dict):
        exog_names = set()
        for series_exog in exog.values():
            exog_names.update(_extract_exog_columns(series_exog))
    else:
        exog_names = _extract_exog_columns(exog)

    unknown_names = [name for name in past_only_exog_names if name not in exog_names]
    if unknown_names:
        raise ValueError(
            f"`past_only_exog` contains names that are not in the historical "
            f"exog of any series: {unknown_names}. Available exog columns: "
            f"{sorted(exog_names, key=str)}."
        )


def _left_pad_context(
    context: dict[str, pd.Series],
    context_exog: dict[str, pd.DataFrame | None] | None,
) -> tuple[dict[str, pd.Series], dict[str, pd.DataFrame | None] | None]:
    """
    Left-pad the context window of every series with NaN to the length of the
    longest one, so that all of them end at their own forecast origin.

    Parameters
    ----------
    context : dict
        Per-series context windows.
    context_exog : dict, None
        Per-series historical exogenous variables, aligned to the index of
        their context.

    Returns
    -------
    context : dict
        Per-series context windows, all of length `width` (the longest
        context) and indexed by `pandas.RangeIndex(width)`.
    context_exog : dict, None
        Per-series historical exogenous variables padded and indexed in the
        same way, or `None` if `context_exog` is `None`.

    Notes
    -----
    The padding is positional: the original timestamps are replaced by a
    `RangeIndex`, so the result does not depend on the frequency or on the
    time zone of each series (no timestamps are generated, which could not
    exist or be ambiguous around a daylight saving change). Adapters that
    declare `requires_equal_length_context` only use the values;
    `FoundationModel` builds the index of the predictions from the unpadded
    context.

    A padded context series with a NumPy dtype is returned as float (a float
    dtype is kept, any other becomes float64). Boolean exog columns (also the
    nullable `boolean` dtype) are cast to float in every series, because a
    bool column cannot hold NaN (pandas would turn it into an `object`
    column). NumPy integer columns become float only in the series that are
    padded, so within a group an integer column can be int or float depending
    on the series. Nullable extension dtypes (`Int64`, `Float64`), in the
    context and in the exog, keep their dtype and hold `pd.NA` in the padded
    rows. Adapters must only rely on whether a column is numeric. The other
    columns keep their dtype. The input objects are not modified.

    """

    width = max(len(series_values) for series_values in context.values())
    index = pd.RangeIndex(width)
    padded_context: dict[str, pd.Series] = {}
    padded_exog: dict[str, pd.DataFrame | None] | None = (
        {} if context_exog is not None else None
    )
    for series_name, series_values in context.items():
        n_pad = width - len(series_values)
        positions = pd.RangeIndex(n_pad, width)
        if n_pad > 0 and isinstance(series_values.dtype, np.dtype):
            # NumPy dtypes: fill an array by position, about 5 times faster
            # than `reindex`. A float dtype is kept, any other becomes float64.
            dtype = (
                series_values.dtype if series_values.dtype.kind == "f" else np.float64
            )
            values = np.full(width, np.nan, dtype=dtype)
            values[n_pad:] = series_values.to_numpy()
            padded_context[series_name] = pd.Series(
                values, index=index, name=series_values.name
            )
        else:
            series_values = series_values.set_axis(positions)
            padded_context[series_name] = (
                series_values.reindex(index) if n_pad > 0 else series_values
            )
        if padded_exog is not None:
            series_exog = context_exog.get(series_name)
            if series_exog is not None:
                series_exog = series_exog.set_axis(positions)
                for col, dtype in series_exog.dtypes.items():
                    if pd.api.types.is_bool_dtype(dtype):
                        series_exog[col] = series_exog[col].astype(float)
                if n_pad > 0:
                    series_exog = series_exog.reindex(index)
            padded_exog[series_name] = series_exog

    return padded_context, padded_exog


def _get_adapter_columns(
    quantiles: list[float] | tuple[float, ...] | None,
    point_forecast_source: str,
    include_point: bool,
) -> tuple[list[float] | None, int, list[int]]:
    """
    Quantile levels to send to the adapter, number of columns it must return
    and positions of the output columns in its arrays.

    Parameters
    ----------
    quantiles : list, tuple, None
        Quantile levels requested to `FoundationModel.predict`, or `None` for
        the point forecast only.
    point_forecast_source : str
        Value of the adapter's `point_forecast_source`: `"median_quantile"`,
        `"same_call"` or `"extra_call"`.
    include_point : bool
        If `True`, the point forecast is returned before the quantiles.
        Ignored when `quantiles` is `None`.

    Returns
    -------
    adapter_quantiles : list, None
        Quantile levels to send to the adapter as Python `float`, a new list
        (the input is not modified), or `None` if `quantiles` is `None`.
    n_columns : int
        Number of columns of the array the adapter must return per series.
    output_idx : list
        Positions, in the adapter's arrays, of the output columns: the point
        forecast first (when it comes from this call), then one per requested
        level, in the requested order.

    Notes
    -----
    - `quantiles=None`: the adapter returns one column, the point forecast.
    - `"median_quantile"`: the adapter returns one column per level sent. With
    `include_point`, the point forecast is the column of 0.5, which is
    inserted in its sorted position when it is not requested, so that a
    sorted request (as from `predict_interval`) stays sorted.
    - `"same_call"`: the adapter returns the point forecast as the first
    column, followed by one column per level. Without `include_point`, the
    first column is dropped.
    - `"extra_call"`: the adapter returns one column per level. The point
    forecast is not in this call: `FoundationModel` calls the adapter again
    with `quantiles=None`.

    The levels are converted to Python `float` because some backends (TabICL,
    TabPFN-TS) reject any other type, such as `int` or `numpy.float32`. A numpy
    scalar is converted through its shortest decimal representation, so that
    `numpy.float32(0.1)` becomes `0.1` and not `0.10000000149011612`, which
    adapters with a fixed set of levels would reject.

    """

    if quantiles is None:
        return None, 1, [0]

    adapter_quantiles = [
        float(str(q)) if isinstance(q, np.floating) else float(q)
        for q in quantiles
    ]
    n_quantiles = len(adapter_quantiles)

    if point_forecast_source == "same_call":
        point_idx = [0] if include_point else []
        quantile_idx = list(range(1, n_quantiles + 1))
        return adapter_quantiles, 1 + n_quantiles, point_idx + quantile_idx

    point_idx = []
    quantile_idx = list(range(n_quantiles))
    if include_point and point_forecast_source == "median_quantile":
        if 0.5 in adapter_quantiles:
            point_idx = [adapter_quantiles.index(0.5)]
        else:
            pos = sum(q < 0.5 for q in adapter_quantiles)
            adapter_quantiles.insert(pos, 0.5)
            point_idx = [pos]
            quantile_idx = [i + (i >= pos) for i in quantile_idx]

    return adapter_quantiles, len(adapter_quantiles), point_idx + quantile_idx


def _resolve_torch_device(
    device: str,
    mps_fallback_message: str | None = None,
    stacklevel: int = 2,
) -> str:
    """
    Resolve a device string to a concrete PyTorch device name.

    If `device` is `"auto"`, the best available accelerator is selected
    in priority order: CUDA > MPS (Apple Silicon) > CPU.

    Parameters
    ----------
    device : str
        Device string. Use `"auto"` for automatic selection, or an
        explicit name such as `"cuda"`, `"mps"`, or `"cpu"`.
    mps_fallback_message : str, default None
        For backends that do not run on MPS. If given and the resolved
        device is MPS (`"auto"` on Apple Silicon without CUDA, or an
        explicit `"mps"` or `"mps:<index>"`), this message is issued as a
        `UserWarning` and `"cpu"` is returned. If `None`, MPS is allowed.
    stacklevel : int, default 2
        `stacklevel` of the warning, so that it points to the user's call.

    Returns
    -------
    device : str
        Resolved device name.

    """

    if device == "auto":
        import torch

        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    if mps_fallback_message is not None and device.startswith("mps"):
        warnings.warn(mps_fallback_message, stacklevel=stacklevel)
        device = "cpu"

    return device


def _set_eval_mode(backend: Any) -> None:
    """
    Set a backend object loaded by the user to evaluation mode, so that
    layers such as dropout are deterministic at inference. Fine-tuning
    usually leaves the model in training mode. The object is changed in
    place and its mode is not restored.

    Parameters
    ----------
    backend : object
        Backend object passed by the user. The object itself and its `model`
        attribute (where the PyTorch module of wrappers such as
        `Chronos2Pipeline` or `TimesFM_2p5_200M_torch` lives) are set to
        evaluation mode if they are in training mode (`training` is `True`)
        and have an `eval` method. Other objects are left unchanged.

    Returns
    -------
    None

    """

    for obj in (backend, getattr(backend, "model", None)):
        is_training = getattr(obj, "training", False) is True
        if is_training and callable(getattr(obj, "eval", None)):
            obj.eval()
