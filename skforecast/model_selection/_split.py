################################################################################
#                     skforecast.model_selection._split                        #
#                                                                              #
# This work by skforecast team is licensed under the BSD 3-Clause License.     #
################################################################################


from __future__ import annotations
import warnings
import numpy as np
import pandas as pd
import itertools

from .. import __version__
from ..utils import (
    _date_range_from_index,
    date_to_index_position,
    _escape_control_chars,
    _escape_html,
    get_style_repr_html
)
from ..utils.utils import _TZ_MISSING_FREQ_HINT
from ..exceptions import IgnoredArgumentWarning
from ._utils import _check_initial_train_size


class BaseFold():
    """
    Base class for all Fold classes in skforecast. All fold classes should specify
    all the parameters that can be set at the class level in their `__init__`.

    Parameters
    ----------
    steps : int, default None
        Number of observations to predict in each fold, also known as the forecast
        horizon or test size.
    initial_train_size : int, str, pandas Timestamp, default None
        Number of observations used for initial training.

        - If an integer, the number of observations used for initial training.
        - If a date string or pandas Timestamp, it is the last date included in 
        the initial training set.
    fold_stride : int, default None
        Number of observations that the start of the test set advances between
        consecutive folds.

        - If `None`, it defaults to the same value as `steps`, meaning that folds
        are placed back-to-back without overlap.
        - If `fold_stride < steps`, test sets overlap and multiple forecasts will
        be generated for the same observations.
        - If `fold_stride > steps`, gaps are left between consecutive test sets.
    window_size : int, pandas DateOffset, default None
        Number of observations needed to generate the autoregressive predictors.
        It sets the start of the last window of each fold. In the backtesting and
        hyperparameter search functions, it is taken from the forecaster. To get
        the same folds when calling `split` directly, use `forecaster.window_size`,
        which already includes the differentiation order of the forecaster. A
        pandas DateOffset (the `window_size` of a `ForecasterEquivalentDate` with
        a DateOffset as `offset`) is converted by `split` into the equivalent
        number of observations, which replaces the value of this attribute.
    refit : bool, int, default False
        Whether to refit the forecaster in each fold.

        - If `True`, the forecaster is refitted in each fold.
        - If `False`, the forecaster is trained only in the first fold.
        - If an integer, the forecaster is trained in the first fold and then refitted
        every `refit` folds.
    fixed_train_size : bool, default True
        Whether the training set keeps its size and moves forward with each fold
        (rolling window, `True`) or grows with each fold (expanding window, `False`).
        Only used when the forecaster is refitted (`refit` is not `False`).
    gap : int, default 0
        Number of observations between the end of the training set and the start of the
        test set.
    skip_folds : int, list, default None
        Folds to leave out of the output.

        - If an integer, only one of every `skip_folds` folds is kept, starting
        with the first one.
        - If a list, the indexes of the folds to leave out. The first fold (0)
        cannot be skipped because it is needed to train the forecaster.

        For example, if `skip_folds=3` and there are 10 folds, the returned folds are
        0, 3, 6, and 9. If `skip_folds=[1, 2, 3]`, the returned folds are 0, 4, 5, 6, 7,
        8, and 9.
    allow_incomplete_fold : bool, default True
        Whether to allow the last fold to include fewer observations than `steps`.
        If `False`, the last fold is excluded if it is incomplete.
    return_all_indexes : bool, default False
        If `True`, each partition of a fold is a `range` with all its positions.
        If `False`, it is a list with its start and end positions. In the
        backtesting and hyperparameter search functions, it is set to `False`.
    verbose : bool, default True
        Whether to print information about the folds when `split` is called. In
        the backtesting and hyperparameter search functions, it is replaced by
        their own `verbose` argument.
    differentiation : int, default None
        **Deprecated** since version 0.27.0, it has no effect and will be removed
        in version 0.29.0. The `window_size` of the forecaster already includes
        its differentiation order.

    Attributes
    ----------
    initial_train_size : int, str, pandas Timestamp
        Number of observations used for initial training, or a date (string or pandas
        Timestamp parseable by pandas) marking the last observation of the training set.
    initial_train_size_as_int : int
        Resolved integer position of `initial_train_size`, set when `split()` is called
        (`None` when `initial_train_size` is `None`).
    window_size : int
        Number of observations needed to generate the autoregressive predictors.
    return_all_indexes : bool
        Whether to return all indexes or only the start and end indexes of each fold.
    verbose : bool
        Whether to print information about generated folds.

    """

    # TODO: Remove in version 0.29.0 together with the deprecated parameters.
    _deprecated_params = ('differentiation',)

    def __init__(
        self,
        steps: int | None = None,
        initial_train_size: int | str | pd.Timestamp | None = None,
        fold_stride: int | None = None,
        window_size: int | pd.DateOffset | None = None,
        differentiation: int | None = None,
        refit: bool | int = False,
        fixed_train_size: bool = True,
        gap: int = 0,
        skip_folds: int | list[int] | None = None,
        allow_incomplete_fold: bool = True,
        return_all_indexes: bool = False,
        verbose: bool = True
    ) -> None:

        self._warn_deprecated_params(
            params     = {'window_size': window_size, 'differentiation': differentiation},
            stacklevel = 4
        )
        self._validate_params(
            cv_name               = type(self).__name__,
            steps                 = steps,
            initial_train_size    = initial_train_size,
            fold_stride           = fold_stride,
            window_size           = window_size,
            differentiation       = differentiation,
            refit                 = refit,
            fixed_train_size      = fixed_train_size,
            gap                   = gap,
            skip_folds            = skip_folds,
            allow_incomplete_fold = allow_incomplete_fold,
            return_all_indexes    = return_all_indexes,
            verbose               = verbose
        )

        self.initial_train_size        = initial_train_size
        self.initial_train_size_as_int = None
        self.window_size               = window_size
        self.differentiation           = differentiation
        self.return_all_indexes        = return_all_indexes
        self.verbose                   = verbose

    def _warn_deprecated_params(
        self,
        params: dict,
        stacklevel: int
    ) -> None:
        """
        Warn when a parameter listed in `_deprecated_params` is set to a value
        other than `None`: `differentiation` in all fold classes and `window_size`
        in `OneStepAheadFold`. These parameters do not change the folds, so their
        values are ignored and not validated.

        Parameters
        ----------
        params : dict
            Parameters set by the user.
        stacklevel : int
            Stack level of the warning, so that it points to the user's code.

        Returns
        -------
        None
        
        """

        # TODO: Remove in version 0.29.0 together with the deprecated parameters.
        cv_name = type(self).__name__
        messages = {
            'differentiation': (
                f"`differentiation` is deprecated since version 0.27.0 and has no "
                f"effect on the folds of `{cv_name}`: the `window_size` of the "
                f"forecaster already includes its differentiation order. It will "
                f"be removed in version 0.29.0."
            ),
            'window_size': (
                f"`window_size` is deprecated since version 0.27.0 and has no "
                f"effect on the fold of `{cv_name}`. It will be removed in "
                f"version 0.29.0."
            ),
        }

        for param in self._deprecated_params:
            if params.get(param) is not None:
                warnings.warn(messages[param], FutureWarning, stacklevel=stacklevel)

    def _validate_params(
        self,
        cv_name: str,
        steps: int | None = None,
        initial_train_size: int | str | pd.Timestamp | None = None,
        fold_stride: int | None = None,
        window_size: int | pd.DateOffset | None = None,
        differentiation: int | None = None,
        refit: bool | int = False,
        fixed_train_size: bool = True,
        gap: int = 0,
        skip_folds: int | list[int] | None = None,
        allow_incomplete_fold: bool = True,
        return_all_indexes: bool = False,
        verbose: bool = True,
        **kwargs
    ) -> None: 
        """
        Validate all input parameters to ensure correctness.
        """

        if cv_name == "TimeSeriesFold":
            if not isinstance(steps, (int, np.integer)) or steps < 1:
                raise ValueError(
                    f"`steps` must be an integer greater than 0. Got {steps}."
                )
            if not isinstance(initial_train_size, (int, np.integer, str, pd.Timestamp, type(None))):
                raise ValueError(
                    f"`initial_train_size` must be an integer greater than 0, a date "
                    f"string, a pandas Timestamp, or None. Got {initial_train_size}."
                )
            if isinstance(initial_train_size, (int, np.integer)) and initial_train_size < 1:
                raise ValueError(
                    f"`initial_train_size` must be an integer greater than 0, "
                    f"a date string, a pandas Timestamp, or None. Got {initial_train_size}."
                )
            if fold_stride is not None:
                if not isinstance(fold_stride, (int, np.integer)) or fold_stride < 1:
                    raise ValueError(
                        f"`fold_stride` must be an integer greater than 0. Got {fold_stride}."
                    )
            if not isinstance(refit, (bool, int, np.integer)):
                raise TypeError(
                    f"`refit` must be a boolean or an integer equal or greater than 0. "
                    f"Got {refit}."
                )
            if isinstance(refit, (int, np.integer)) and not isinstance(refit, bool) and refit < 0:
                raise TypeError(
                    f"`refit` must be a boolean or an integer equal or greater than 0. "
                    f"Got {refit}."
                )
            if not isinstance(fixed_train_size, bool):
                raise TypeError(
                    f"`fixed_train_size` must be a boolean: `True`, `False`. "
                    f"Got {fixed_train_size}."
                )
            if not isinstance(gap, (int, np.integer)) or gap < 0:
                raise ValueError(
                    f"`gap` must be an integer greater than or equal to 0. Got {gap}."
                )
            if skip_folds is not None:
                if not isinstance(skip_folds, (int, np.integer, list, type(None))):
                    raise TypeError(
                        f"`skip_folds` must be an integer greater than 0, a list of "
                        f"integers or `None`. Got {skip_folds}."
                    )
                if isinstance(skip_folds, (int, np.integer)) and skip_folds < 1:
                    raise ValueError(
                        f"`skip_folds` must be an integer greater than 0, a list of "
                        f"integers or `None`. Got {skip_folds}."
                    )
                if isinstance(skip_folds, list) and any([x < 1 for x in skip_folds]):
                    raise ValueError(
                        f"`skip_folds` list must contain integers greater than or "
                        f"equal to 1. The first fold is always needed to train the "
                        f"forecaster. Got {skip_folds}."
                    ) 
            if not isinstance(allow_incomplete_fold, bool):
                raise TypeError(
                    f"`allow_incomplete_fold` must be a boolean: `True`, `False`. "
                    f"Got {allow_incomplete_fold}."
                )
            
        if cv_name == "OneStepAheadFold":
            if not isinstance(initial_train_size, (int, np.integer, str, pd.Timestamp)):
                raise ValueError(
                    f"`initial_train_size` must be an integer greater than 0, a date "
                    f"string, or a pandas Timestamp. Got {initial_train_size}."
                )
            if isinstance(initial_train_size, (int, np.integer)) and initial_train_size < 1:
                raise ValueError(
                    f"`initial_train_size` must be an integer greater than 0, "
                    f"a date string, or a pandas Timestamp. Got {initial_train_size}."
                )
        
        # NOTE: Deprecated parameters are not validated because their values
        # are ignored (`differentiation` in all classes, `window_size` in
        # `OneStepAheadFold`).
        if 'window_size' not in self._deprecated_params and (
            not isinstance(window_size, (int, np.integer, pd.offsets.BaseOffset, type(None)))
            or isinstance(window_size, (int, np.integer))
            and window_size < 1
        ):
            raise ValueError(
                f"`window_size` must be an integer greater than 0. Got {window_size}."
            )
            
        if not isinstance(return_all_indexes, bool):
            raise TypeError(
                f"`return_all_indexes` must be a boolean: `True`, `False`. "
                f"Got {return_all_indexes}."
            )
        
        if not isinstance(verbose, bool):
            raise TypeError(
                f"`verbose` must be a boolean: `True`, `False`. "
                f"Got {verbose}."
            )

    def _extract_index(
        self,
        X: pd.Series | pd.DataFrame | pd.Index | dict[str, pd.Series | pd.DataFrame]
    ) -> pd.Index:
        """
        Extracts and returns the index from the input data X.

        Parameters
        ----------
        X : pandas Series, pandas DataFrame, pandas Index, dict
            Time series data or index to split.

        Returns
        -------
        idx : pandas Index
            Index extracted from the input data.
        
        """

        if isinstance(X, (pd.Series, pd.DataFrame)):
            idx = X.index
        elif isinstance(X, dict):
            indexes_freq = set()
            not_valid_index = []
            min_index = []
            max_index = []
            # NOTE: The longest index is the most likely to contain a daylight saving
            # change, used to identify the convention of timezone-aware indexes.
            longest_index = None
            for k, v in X.items():
                if v is None:
                    continue

                idx = v.index
                if longest_index is None or len(idx) > len(longest_index):
                    longest_index = idx
                if isinstance(idx, pd.DatetimeIndex):
                    indexes_freq.add(idx.freq)
                elif isinstance(idx, pd.RangeIndex):
                    indexes_freq.add(idx.step)
                else:
                    not_valid_index.append(k)

                min_index.append(idx[0])
                max_index.append(idx[-1])

            if not_valid_index:
                raise TypeError(
                    f"If `X` is a dictionary, all series must have a Pandas "
                    f"RangeIndex or DatetimeIndex with the same step/frequency. "
                    f"Review series: {not_valid_index}"
                )

            if None in indexes_freq:
                is_tz_aware = any(
                    isinstance(v.index, pd.DatetimeIndex) and v.index.tz is not None
                    for v in X.values()
                    if v is not None
                )
                hint = _TZ_MISSING_FREQ_HINT if is_tz_aware else ""
                raise ValueError(
                    f"If `X` is a dictionary, all series must have a Pandas "
                    f"RangeIndex or DatetimeIndex with the same step/frequency. "
                    f"Found series with no frequency or step.{hint}"
                )
            if not len(indexes_freq) == 1:
                # NOTE: Sorted by their text: frequencies of different types
                # (e.g. `Day` and `MonthBegin`, or a frequency and a step)
                # cannot be compared, and since pandas 3 neither can two `Day`.
                raise ValueError(
                    f"If `X` is a dictionary, all series must have a Pandas "
                    f"RangeIndex or DatetimeIndex with the same step/frequency. "
                    f"Found frequencies: {sorted(indexes_freq, key=str)}"
                )
            
            if isinstance(idx, pd.DatetimeIndex):
                idx = _date_range_from_index(
                          index = longest_index, 
                          start = min(min_index), 
                          end   = max(max_index),
                          freq  = indexes_freq.pop()
                      )
            else:
                idx = pd.RangeIndex(
                    start=min(min_index), stop=max(max_index) + 1, step=indexes_freq.pop()
                )
        else:
            idx = X
            
        return idx

    def set_params(
        self, 
        params: dict
    ) -> None:
        """
        Set the parameters of the Fold object. Before overwriting the current 
        parameters, the input parameters are validated to ensure correctness.

        Parameters
        ----------
        params : dict
            Dictionary with the parameters to set.
        
        Returns
        -------
        None
        
        """

        if not isinstance(params, dict):
            raise TypeError(
                f"`params` must be a dictionary. Got {type(params)}."
            )

        self._warn_deprecated_params(params=params, stacklevel=3)

        current_params = dict(vars(self))
        unknown_params = set(params.keys()) - set(current_params.keys())
        if unknown_params:
            warnings.warn(
                f"Unknown parameters: {unknown_params}. They have been ignored.",
                IgnoredArgumentWarning
            )

        filtered_params = {k: v for k, v in params.items() if k in current_params}
        updated_params = {'cv_name': type(self).__name__, **current_params, **filtered_params}

        self._validate_params(**updated_params)
        for key, value in updated_params.items():
            setattr(self, key, value)


class OneStepAheadFold(BaseFold):
    """
    Split time series data into a single train and test fold to evaluate
    one-step-ahead predictions. The training set contains the first
    `initial_train_size` observations and the test set the rest of the series.

    It is the faster alternative to `TimeSeriesFold` in the hyperparameter search
    functions (`grid_search_forecaster`, `bayesian_search_forecaster`, ...): the
    forecaster is trained once, and each observation of the test set is predicted
    one step ahead from the observed values. It is not accepted by the
    backtesting functions. The `split` method can also be called directly to
    inspect the fold.

    Parameters
    ----------
    initial_train_size : int, str, pandas Timestamp
        Number of observations used for initial training.

        - If an integer, the number of observations used for initial training.
        - If a date string or pandas Timestamp, it is the last date included in 
        the initial training set.
    return_all_indexes : bool, default False
        If `True`, each partition of the fold is a list with a `range` with all its
        positions. If `False`, it is a list with its start and end positions.
    verbose : bool, default True
        Whether to print information about the fold when `split` is called. The
        hyperparameter search functions do not call `split`, so they print nothing.
    window_size : int, default None
        **Deprecated** since version 0.27.0, it has no effect and will be removed
        in version 0.29.0.
    differentiation : int, default None
        **Deprecated** since version 0.27.0, it has no effect and will be removed
        in version 0.29.0.

    Attributes
    ----------
    initial_train_size : int, str, pandas Timestamp
        Number of observations used for initial training, or a date (string or pandas
        Timestamp parseable by pandas) marking the last observation of the training set.
    initial_train_size_as_int : int
        Resolved integer position of `initial_train_size`, set when `split()` is called.
    return_all_indexes : bool
        Whether to return all indexes or only the start and end indexes of each fold.
    verbose : bool
        Whether to print information about generated folds.

    """

    # TODO: Remove in version 0.29.0 together with the deprecated parameters.
    _deprecated_params = ('window_size', 'differentiation')

    def __init__(
        self,
        initial_train_size: int | str | pd.Timestamp,
        window_size: int | None = None,
        differentiation: int | None = None,
        return_all_indexes: bool = False,
        verbose: bool = True
    ) -> None:
        
        super().__init__(
            initial_train_size = initial_train_size,
            window_size        = window_size,
            differentiation    = differentiation,
            return_all_indexes = return_all_indexes,
            verbose            = verbose
        )

    def __repr__(
        self
    ) -> str:
        """
        Information displayed when printed.
        """

        info = (
            f"OneStepAheadFold(\n"
            f"    initial_train_size = {self.initial_train_size},\n"
            f"    return_all_indexes = {self.return_all_indexes},\n"
            f"    verbose            = {self.verbose},\n"
            f")"
        )
            
        return _escape_control_chars(info)
    
    def _repr_html_(self) -> str:
        """
        HTML representation of the object.
        The "General Information" section is expanded by default.
        """

        style, unique_id = get_style_repr_html()
        content = f"""
        <div class="container-{unique_id}">
            <p style="font-size: 1.5em; font-weight: bold; margin-block-start: 0.83em; margin-block-end: 0.83em;">{type(self).__name__}</p>
            <details open>
                <summary>General Information</summary>
                <ul>
                    <li><strong>Initial train size:</strong> {_escape_html(self.initial_train_size)}</li>
                    <li><strong>Initial train size as int:</strong> {_escape_html(self.initial_train_size_as_int)}</li>
                    <li><strong>Return all indexes:</strong> {_escape_html(self.return_all_indexes)}</li>
                </ul>
            </details>
            <p>
                <a href="https://skforecast.org/{__version__}/api/model_selection.html#skforecast.model_selection._split.OneStepAheadFold">&#128214; <strong>API Reference</strong></a>
                &nbsp;&nbsp;
                <a href="https://skforecast.org/{__version__}/faq/parameters-search-backtesting-vs-one-step-ahead.html">&#128221; <strong>User Guide</strong></a>
            </p>
        </div>
        """

        return style + content
    
    def split(
        self,
        X: pd.Series | pd.DataFrame | pd.Index | dict[str, pd.Series | pd.DataFrame],
        as_pandas: bool = False
    ) -> list | pd.DataFrame:
        """
        Split the time series data into train and test folds.

        Parameters
        ----------
        X : pandas Series, DataFrame, Index, or dictionary
            Time series data or index to split.
        as_pandas : bool, default False
            If True, the folds are returned as a DataFrame. This is useful to visualize
            the folds in a more interpretable way.
        
        Returns
        -------
        fold : list, pandas DataFrame
            A list with the fold number, 2 lists with positions and a boolean:

            - fold: fold number.
            - [train_start, train_end]: list with the start and end positions of the
            training set.
            - [test_start, test_end]: list with the start and end positions of the test
            set. These are the observations used to evaluate the forecaster.
            - fit_forecaster: boolean indicating whether the forecaster should be fitted
            in this fold.
        
            It is important to note that the returned values are the positions of the
            observations and not the actual values of the index, so they can be used to
            slice the data directly using iloc. If `return_all_indexes` is `True`, each
            list contains a `range` with all the positions instead.

            If `as_pandas` is `True`, the fold is returned as a DataFrame with the
            following columns: 'fold', 'train_start', 'train_end', 'test_start', 
            'test_end', 'fit_forecaster'. With `return_all_indexes=True`, the
            columns are 'fold', 'train_index', 'test_index', 'fit_forecaster'.

            Following the python convention, the start index is inclusive and the end
            index is exclusive. This means that the last index is not included in the
            slice.
        
        """

        if not isinstance(X, (pd.Series, pd.DataFrame, pd.Index, dict)):
            raise TypeError(
                f"X must be a pandas Series, DataFrame, Index or a dictionary. "
                f"Got {type(X)}."
            )

        index = self._extract_index(X)

        initial_train_size_as_int = date_to_index_position(
                                        index        = index,
                                        date_input   = self.initial_train_size,
                                        method       = 'validation',
                                        date_literal = 'initial_train_size'
                                    )
        self.initial_train_size_as_int = initial_train_size_as_int

        fold = [
            0,
            [0, initial_train_size_as_int - 1],
            [initial_train_size_as_int, len(index)],
            True
        ]

        if self.verbose:
            self._print_info(
                index=index, fold=fold, initial_train_size_as_int=initial_train_size_as_int
            )

        # NOTE: +1 to prevent iloc pandas from deleting the last observation
        if self.return_all_indexes:
            fold = [
                fold[0], 
                [range(fold[1][0], fold[1][1] + 1)],
                [range(fold[2][0], fold[2][1])],
                fold[3]
            ]
        else:
            fold = [
                fold[0], 
                [fold[1][0], fold[1][1] + 1],
                [fold[2][0], fold[2][1]],
                fold[3]
            ]

        if as_pandas:
            if not self.return_all_indexes:
                fold = pd.DataFrame(
                    data = [[fold[0]] + list(itertools.chain(*fold[1:-1])) + [fold[-1]]],
                    columns = [
                        'fold',
                        'train_start',
                        'train_end',
                        'test_start',
                        'test_end',
                        'fit_forecaster'
                    ],
                )
            else:
                fold = pd.DataFrame(
                    data = [fold],
                    columns = [
                        'fold',
                        'train_index',
                        'test_index',
                        'fit_forecaster'
                    ],
                )

        return fold

    def _print_info(
        self,
        index: pd.Index,
        fold: list[list[int]],
        initial_train_size_as_int: int
    ) -> None:
        """
        Print information about folds.

        Parameters
        ----------
        index : pandas Index
            Index of the time series data.
        fold : list
            A list of lists containing the indices (position) of the fold.
        initial_train_size_as_int : int
            Resolved integer position of `initial_train_size`.

        Returns
        -------
        None

        """

        test_length = len(index) - initial_train_size_as_int

        print("Information of folds")
        print("--------------------")
        print(
            f"Number of observations in train: {initial_train_size_as_int}"
        )
        print(
            f"Number of observations in test: {test_length}"
        )
        
        training_start = index[fold[1][0]]
        training_end = index[fold[1][-1]]
        test_start  = index[fold[2][0]]
        test_end    = index[fold[2][-1] - 1]
        
        print(
            f"Training : {training_start} -- {training_end} (n={initial_train_size_as_int})"
        )
        print(
            f"Test     : {test_start} -- {test_end} (n={test_length})"
        )
        print("")


class TimeSeriesFold(BaseFold):
    """
    Generate the train and test folds used for time series cross-validation with
    a rolling or expanding window scheme. Starting from `initial_train_size`, the
    origin advances `fold_stride` observations in each fold and `steps` observations
    are forecasted ahead, optionally leaving a `gap` between the training data and
    the forecast horizon.

    This is the cross-validation strategy expected by the backtesting functions
    (`backtesting_forecaster`, `backtesting_forecaster_multiseries`, ...) and by the
    hyperparameter search functions (`grid_search_forecaster`,
    `random_search_forecaster`, `bayesian_search_forecaster`, ...), where it is
    passed through the `cv` argument. The `split` method can also be called directly
    to inspect the resulting folds.

    The user always provides `initial_train_size` (it can only be `None` when reusing
    an already fitted forecaster). The argument `window_size` is taken from the
    forecaster automatically when the object is used inside a backtesting or
    hyperparameter search, so it does not need to be set manually in that context.

    Parameters
    ----------
    steps : int
        Number of observations to predict in each fold, also known as the forecast
        horizon or test size.
    initial_train_size : int, str, pandas Timestamp, default None
        Number of observations used for initial training. 
        
        - If `None`, there is no initial training: the forecaster must be already
        fitted, and `window_size` is needed to build the first last window.
        - If an integer, the number of observations used for initial training.
        - If a date string or pandas Timestamp, it is the last date included in 
        the initial training set.
    fold_stride : int, default None
        Number of observations that the start of the test set advances between
        consecutive folds.

        - If `None`, it defaults to the same value as `steps`, meaning that folds
        are placed back-to-back without overlap.
        - If `fold_stride < steps`, test sets overlap and multiple forecasts will
        be generated for the same observations.
        - If `fold_stride > steps`, gaps are left between consecutive test sets.
        **New in version 0.18.0**
    window_size : int, pandas DateOffset, default None
        Number of observations needed to generate the autoregressive predictors.
        It sets the start of the last window of each fold. In the backtesting and
        hyperparameter search functions, it is taken from the forecaster. To get
        the same folds when calling `split` directly, use `forecaster.window_size`,
        which already includes the differentiation order of the forecaster. A
        pandas DateOffset (the `window_size` of a `ForecasterEquivalentDate` with
        a DateOffset as `offset`) is converted by `split` into the equivalent
        number of observations, which replaces the value of this attribute.
    refit : bool, int, default False
        Whether to refit the forecaster in each fold.

        - If `True`, the forecaster is refitted in each fold.
        - If `False`, the forecaster is trained only in the first fold.
        - If an integer, the forecaster is trained in the first fold and then refitted
        every `refit` folds.
    fixed_train_size : bool, default True
        Whether the training set keeps its size and moves forward with each fold
        (rolling window, `True`) or grows with each fold (expanding window, `False`).
        Only used when the forecaster is refitted (`refit` is not `False`).
    gap : int, default 0
        Number of observations between the end of the training set and the start of the
        test set.
    skip_folds : int, list, default None
        Folds to leave out of the output.

        - If an integer, only one of every `skip_folds` folds is kept, starting
        with the first one.
        - If a list, the indexes of the folds to leave out. The first fold (0)
        cannot be skipped because it is needed to train the forecaster.

        For example, if `skip_folds=3` and there are 10 folds, the returned folds are
        0, 3, 6, and 9. If `skip_folds=[1, 2, 3]`, the returned folds are 0, 4, 5, 6, 7,
        8, and 9.
    allow_incomplete_fold : bool, default True
        Whether to allow the last fold to include fewer observations than `steps`.
        If `False`, the last fold is excluded if it is incomplete.
    return_all_indexes : bool, default False
        If `True`, each partition of a fold is a `range` with all its positions.
        If `False`, it is a list with its start and end positions. In the
        backtesting and hyperparameter search functions, it is set to `False`.
    verbose : bool, default True
        Whether to print information about the folds when `split` is called. In
        the backtesting and hyperparameter search functions, it is replaced by
        their own `verbose` argument.
    differentiation : int, default None
        **Deprecated** since version 0.27.0, it has no effect and will be removed
        in version 0.29.0. The `window_size` of the forecaster already includes
        its differentiation order.

    Attributes
    ----------
    steps : int
        Number of observations to predict in each fold, also known as the forecast
        horizon or test size.
    initial_train_size : int, str, pandas Timestamp
        Number of observations used for initial training, or a date (string or pandas
        Timestamp parseable by pandas) marking the last observation of the training set.
        If `None`, the forecaster is not trained in the first fold.
    initial_train_size_as_int : int
        Resolved integer position of `initial_train_size`, set when `split()` is called
        (`None` when `initial_train_size` is `None`).
    fold_stride : int
        Number of observations that the start of the test set advances between
        consecutive folds.
    overlapping_folds : bool
        Whether the folds overlap.
    window_size : int
        Number of observations needed to generate the autoregressive predictors.
    refit : bool, int
        Whether to refit the forecaster in each fold.
    fixed_train_size : bool
        Whether the training size is fixed or increases in each fold.
    gap : int
        Number of observations between the end of the training set and the start of the
        test set.
    skip_folds : int, list
        Number of folds to skip.
    allow_incomplete_fold : bool
        Whether to allow the last fold to include fewer observations than `steps`.
    return_all_indexes : bool
        Whether to return all indexes or only the start and end indexes of each fold.
    verbose : bool
        Whether to print information about generated folds.

    Notes
    -----
    Returned values are the positions of the observations and not the actual values of
    the index, so they can be used to slice the data directly using iloc. For example,
    if the input series is `X = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19]`, the 
    `initial_train_size = 3`, `window_size = 2`, `steps = 4`, and `gap = 1`,
    the output of the first fold will be: [0, [0, 3], [1, 3], [3, 8], [4, 8], True].

    The first element is the fold number, the first list `[0, 3]` indicates that 
    the training set goes from the first to the third observation. The second 
    list `[1, 3]` indicates that the last window seen by the forecaster during 
    training goes from the second to the third observation. The third list `[3, 8]` 
    indicates that the forecaster predicts from the fourth to the eighth
    observation: the gap (fourth observation) and the test set. The fourth list
    `[4, 8]` indicates that the test set, after the gap, goes from the fifth to
    the eighth observation; these are the observations used to evaluate the
    forecaster. The boolean `True` indicates that the forecaster will be trained
    in this fold.

    Following the python convention, the start index is inclusive and the end index is
    exclusive. This means that the last index is not included in the slice.

    As an example, with `initial_train_size=50`, `steps=30`, and `fold_stride=7`,
    the first test fold will cover observations [50, 80), the second fold [57, 87),
    and the third fold [64, 94). This configuration produces multiple forecasts
    for the same observations, which is often desirable in rolling-origin
    evaluation.

    """

    def __init__(
        self,
        steps: int,
        initial_train_size: int | str | pd.Timestamp | None = None,
        fold_stride: int | None = None,
        window_size: int | pd.DateOffset | None = None,
        differentiation: int | None = None,
        refit: bool | int = False,
        fixed_train_size: bool = True,
        gap: int = 0,
        skip_folds: int | list[int] | None = None,
        allow_incomplete_fold: bool = True,
        return_all_indexes: bool = False,
        verbose: bool = True
    ) -> None:
            
        super().__init__(
            steps                 = steps,
            initial_train_size    = initial_train_size,
            fold_stride           = fold_stride,
            window_size           = window_size,
            differentiation       = differentiation,
            refit                 = refit,
            fixed_train_size      = fixed_train_size,
            gap                   = gap,
            skip_folds            = skip_folds,
            allow_incomplete_fold = allow_incomplete_fold,
            return_all_indexes    = return_all_indexes,
            verbose               = verbose
        )

        self.steps                 = steps
        self.fold_stride           = fold_stride if fold_stride is not None else steps
        self.overlapping_folds     = self.fold_stride < self.steps
        self.refit                 = refit
        self.fixed_train_size      = fixed_train_size
        self.gap                   = gap
        self.skip_folds            = skip_folds
        self.allow_incomplete_fold = allow_incomplete_fold

    def __repr__(
        self
    ) -> str:
        """
        Information displayed when printed.
        """

        info = (
            f"TimeSeriesFold(\n"
            f"    initial_train_size    = {self.initial_train_size},\n"
            f"    steps                 = {self.steps},\n"
            f"    fold_stride           = {self.fold_stride},\n"
            f"    window_size           = {self.window_size},\n"
            f"    refit                 = {self.refit},\n"
            f"    fixed_train_size      = {self.fixed_train_size},\n"
            f"    gap                   = {self.gap},\n"
            f"    skip_folds            = {self.skip_folds},\n"
            f"    allow_incomplete_fold = {self.allow_incomplete_fold},\n"
            f"    return_all_indexes    = {self.return_all_indexes},\n"
            f"    verbose               = {self.verbose},\n"
            f")"
        )

        return _escape_control_chars(info)
    
    def _repr_html_(self) -> str:
        """
        HTML representation of the object.
        The "General Information" section is expanded by default.
        """

        style, unique_id = get_style_repr_html()
        content = f"""
        <div class="container-{unique_id}">
            <p style="font-size: 1.5em; font-weight: bold; margin-block-start: 0.83em; margin-block-end: 0.83em;">{type(self).__name__}</p>
            <details open>
                <summary>General Information</summary>
                <ul>
                    <li><strong>Initial train size:</strong> {_escape_html(self.initial_train_size)}</li>
                    <li><strong>Initial train size as int:</strong> {_escape_html(self.initial_train_size_as_int)}</li>
                    <li><strong>Steps:</strong> {_escape_html(self.steps)}</li>
                    <li><strong>Fold stride:</strong> {_escape_html(self.fold_stride)}</li>
                    <li><strong>Overlapping folds:</strong> {_escape_html(self.overlapping_folds)}</li>
                    <li><strong>Window size:</strong> {_escape_html(self.window_size)}</li>
                    <li><strong>Refit:</strong> {_escape_html(self.refit)}</li>
                    <li><strong>Fixed train size:</strong> {_escape_html(self.fixed_train_size)}</li>
                    <li><strong>Gap:</strong> {_escape_html(self.gap)}</li>
                    <li><strong>Skip folds:</strong> {_escape_html(self.skip_folds)}</li>
                    <li><strong>Allow incomplete fold:</strong> {_escape_html(self.allow_incomplete_fold)}</li>
                    <li><strong>Return all indexes:</strong> {_escape_html(self.return_all_indexes)}</li>
                </ul>
            </details>
            <p>
                <a href="https://skforecast.org/{__version__}/api/model_selection.html#skforecast.model_selection._split.TimeSeriesFold">&#128214; <strong>API Reference</strong></a>
                &nbsp;&nbsp;
                <a href="https://skforecast.org/{__version__}/user_guides/backtesting.html#timeseriesfold">&#128221; <strong>User Guide</strong></a>
            </p>
        </div>
        """
        
        return style + content

    def split(
        self,
        X: pd.Series | pd.DataFrame | pd.Index | dict[str, pd.Series | pd.DataFrame],
        as_pandas: bool = False
    ) -> list | pd.DataFrame:
        """
        Split the time series data into train and test folds.

        Parameters
        ----------
        X : pandas Series, pandas DataFrame, pandas Index, dict
            Time series data or index to split.
        as_pandas : bool, default False
            If True, the folds are returned as a DataFrame. This is useful to visualize
            the folds in a more interpretable way.

        Returns
        -------
        folds : list, pandas DataFrame
            A list with one element per fold, containing the fold number, 4 lists
            with positions and a boolean:

            - fold: fold number.
            - [train_start, train_end]: list with the start and end positions of the
            training set.
            - [last_window_start, last_window_end]: list with the start and end positions
            of the last window seen by the forecaster during training. The last window
            is used to generate the lags used as predictors. In the backtesting
            functions, `window_size` includes the differentiation order of the
            forecaster, so the interval also covers the observations needed to
            differentiate. If the argument `window_size` is `None`, this list is
            empty.
            - [test_start, test_end]: list with the start and end positions of the
            observations predicted in the fold, from the end of the last window: the
            `gap` followed by the test set.
            - [test_start_with_gap, test_end_with_gap]: list with the start and end
            positions of the test set, after the `gap`. These are the observations
            used to evaluate the forecaster. Without gap, they are the same as
            [test_start, test_end].
            - fit_forecaster: boolean indicating whether the forecaster should be fitted
            in this fold.

            It is important to note that the returned values are the positions of the
            observations and not the actual values of the index, so they can be used to
            slice the data directly using iloc. If `return_all_indexes` is `True`, the
            lists are replaced by `range` objects with all the positions.

            If `as_pandas` is `True`, the folds are returned as a DataFrame with the
            following columns: 'fold', 'train_start', 'train_end', 'last_window_start',
            'last_window_end', 'test_start', 'test_end', 'test_start_with_gap',
            'test_end_with_gap', 'fit_forecaster'. With `return_all_indexes=True`,
            the columns are 'fold', 'train_index', 'last_window_index', 'test_index',
            'test_index_with_gap', 'fit_forecaster'.

            Following the python convention, the start index is inclusive and the end
            index is exclusive. This means that the last index is not included in the
            slice.

        """

        if not isinstance(X, (pd.Series, pd.DataFrame, pd.Index, dict)):
            raise TypeError(
                f"X must be a pandas Series, DataFrame, Index or a dictionary. "
                f"Got {type(X)}."
            )
        
        window_size_as_date_offset = isinstance(self.window_size, pd.offsets.BaseOffset)
        if window_size_as_date_offset:
            # Calculate the window_size in steps. This is not a exact calculation
            # because the offset follows the calendar rules and the distance between
            # two dates may not be constant.
            first_valid_index = X.index[-1] - self.window_size
            try:
                window_size_idx_start = X.index.get_loc(first_valid_index)
                window_size_idx_end = X.index.get_loc(X.index[-1])
                self.window_size = window_size_idx_end - window_size_idx_start
            except KeyError:
                raise ValueError(
                    f"The length of `y` ({len(X)}), must be greater than or equal "
                    f"to the window size ({self.window_size}). This is because "
                    f"the offset (forecaster.offset) is larger than the available "
                    f"data. Try to decrease the size of the offset (forecaster.offset), "
                    f"the number of `n_offsets` (forecaster.n_offsets) or increase the "
                    f"size of `y`."
                )
        
        if self.initial_train_size is None:
            if self.window_size is None:
                raise ValueError(
                    "To use split method when `initial_train_size` is None, "
                    "`window_size` must be an integer greater than 0. "
                    "Although no initial training is done and all data is used to "
                    "evaluate the model, the first `window_size` observations are "
                    "needed to create the initial predictors. Got `window_size` = None."
                )
            if self.refit:
                raise ValueError(
                    "`refit` is only allowed when `initial_train_size` is not `None`. "
                    "Set `refit` to `False` if you want to use `initial_train_size = None`."
                )
            externally_fitted = True
            initial_train_size = self.window_size
        else:
            if self.window_size is None:
                warnings.warn(
                    "Last window cannot be calculated because `window_size` is None.",
                    IgnoredArgumentWarning
                )
            externally_fitted = False
            initial_train_size = self.initial_train_size

        index = self._extract_index(X)
        idx = range(len(index))
        folds = []
        i = 0

        initial_train_size_as_int = date_to_index_position(
                                        index        = index,
                                        date_input   = initial_train_size,
                                        method       = 'validation',
                                        date_literal = 'initial_train_size'
                                    )

        # NOTE: When `initial_train_size` is None, the forecaster is already
        # fitted and the first fold only needs the last window, so
        # `initial_train_size` is set to `window_size` on purpose.
        if window_size_as_date_offset and self.initial_train_size is not None:
            _check_initial_train_size(
                initial_train_size       = initial_train_size_as_int,
                initial_train_size_input = self.initial_train_size,
                data_length              = len(index),
                data_length_name         = "the length of the series",
                window_size              = self.window_size
            )

        if self.allow_incomplete_fold:
            # At least one observation after the gap to allow incomplete fold
            if len(index) <= initial_train_size_as_int + self.gap:
                raise ValueError(
                    f"The time series must have more than `initial_train_size + gap` "
                    f"observations to create at least one fold.\n"
                    f"    Time series length: {len(index)}\n"
                    f"    Required > {initial_train_size_as_int + self.gap}\n"
                    f"    initial_train_size: {initial_train_size_as_int}\n"
                    f"    gap: {self.gap}\n"
                )
        else:
            # At least one complete fold
            if len(index) < initial_train_size_as_int + self.gap + self.steps:
                raise ValueError(
                    f"The time series must have at least `initial_train_size + gap + steps` "
                    f"observations to create a minimum of one complete fold "
                    f"(allow_incomplete_fold=False).\n"
                    f"    Time series length: {len(index)}\n"
                    f"    Required >= {initial_train_size_as_int + self.gap + self.steps}\n"
                    f"    initial_train_size: {initial_train_size_as_int}\n"
                    f"    gap: {self.gap}\n"
                    f"    steps: {self.steps}\n"
                )

        while initial_train_size_as_int + (i * self.fold_stride) + self.gap < len(index):

            if self.refit:
                # NOTE: If `fixed_train_size` the train size doesn't increase but
                # moves by `fold_stride` positions in each iteration. If `False`,
                # the train size increases by `fold_stride` in each iteration.
                train_iloc_start = i * (self.fold_stride) if self.fixed_train_size else 0
                train_iloc_end = initial_train_size_as_int + i * (self.fold_stride)
                test_iloc_start = train_iloc_end
            else:
                # NOTE: The train size doesn't increase and doesn't move.
                train_iloc_start = 0
                train_iloc_end = initial_train_size_as_int
                test_iloc_start = initial_train_size_as_int + i * (self.fold_stride)
            
            if self.window_size is not None:
                # NOTE: When window_size > test_iloc_start (e.g. a large
                # context_length for ForecasterFoundation on a short series),
                # the difference is negative and must be clamped to 0 so the
                # last_window contains all available history up to
                # test_iloc_start rather than exactly window_size
                # observations. A small negative value cannot be passed to the
                # slice directly: Python interprets it as an offset from the
                # end, producing an empty last_window.
                last_window_iloc_start = max(0, test_iloc_start - self.window_size)

            test_iloc_end = test_iloc_start + self.gap + self.steps
        
            partitions = [
                idx[train_iloc_start : train_iloc_end],
                idx[last_window_iloc_start : test_iloc_start] if self.window_size is not None else [],
                idx[test_iloc_start : test_iloc_end],
                idx[test_iloc_start + self.gap : test_iloc_end]
            ]
            folds.append(partitions)
            i += 1

        # NOTE: Delete all incomplete folds at the end if not allowed
        n_removed_folds = 0
        if not self.allow_incomplete_fold:
            # NOTE: While folds and the last "test_index_with_gap" is incomplete,
            # calculating len of range objects
            while folds and len(folds[-1][3]) < self.steps:
                folds.pop()
                n_removed_folds += 1

        # Replace partitions inside folds with length 0 with `None`
        folds = [
            [partition if len(partition) > 0 else None for partition in fold] 
            for fold in folds
        ]

        # Create a flag to know whether to train the forecaster
        if self.refit == 0:
            self.refit = False
            
        if isinstance(self.refit, bool):
            fit_forecaster = [self.refit] * len(folds)
            fit_forecaster[0] = True
        else:
            fit_forecaster = [False] * len(folds)
            for i in range(0, len(fit_forecaster), self.refit): 
                fit_forecaster[i] = True
        
        for i in range(len(folds)): 
            folds[i].insert(0, i)
            folds[i].append(fit_forecaster[i])
            if fit_forecaster[i] is False:
                folds[i][1] = folds[i - 1][1]

        index_to_skip = []
        if self.skip_folds is not None:
            if isinstance(self.skip_folds, (int, np.integer)) and self.skip_folds > 0:
                index_to_keep = np.arange(0, len(folds), self.skip_folds)
                index_to_skip = np.setdiff1d(np.arange(0, len(folds)), index_to_keep, assume_unique=True)
                index_to_skip = [int(x) for x in index_to_skip]  # Required since numpy 2.0
            if isinstance(self.skip_folds, list):
                index_to_skip = [i for i in self.skip_folds if i < len(folds)]
        
        if self.verbose:
            self._print_info(
                index                     = index,
                folds                     = folds,
                externally_fitted         = externally_fitted,
                n_removed_folds           = n_removed_folds,
                index_to_skip             = index_to_skip,
                initial_train_size_as_int = initial_train_size_as_int
            )

        folds = [fold for i, fold in enumerate(folds) if i not in index_to_skip]
        if not self.return_all_indexes:
            # NOTE: +1 to prevent iloc pandas from deleting the last observation
            folds = [
                [
                    fold[0],
                    [fold[1][0], fold[1][-1] + 1],
                    (
                        [fold[2][0], fold[2][-1] + 1]
                        if self.window_size is not None
                        else []
                    ),
                    [fold[3][0], fold[3][-1] + 1],
                    [fold[4][0], fold[4][-1] + 1],
                    fold[5],
                ]
                for fold in folds
            ]

        if externally_fitted:
            self.initial_train_size_as_int = None
            folds[0][5] = False
        else:
            self.initial_train_size_as_int = initial_train_size_as_int

        if as_pandas:
            if self.window_size is None:
                for fold in folds:
                    fold[2] = [None, None]

            if not self.return_all_indexes:
                folds = pd.DataFrame(
                    data = [[fold[0]] + list(itertools.chain(*fold[1:-1])) + [fold[-1]] for fold in folds],
                    columns = [
                        'fold',
                        'train_start',
                        'train_end',
                        'last_window_start',
                        'last_window_end',
                        'test_start',
                        'test_end',
                        'test_start_with_gap',
                        'test_end_with_gap',
                        'fit_forecaster'
                    ],
                )
            else:
                folds = pd.DataFrame(
                    data = folds,
                    columns = [
                        'fold',
                        'train_index',
                        'last_window_index',
                        'test_index',
                        'test_index_with_gap',
                        'fit_forecaster'
                    ],
                )

        return folds

    def _print_info(
        self,
        index: pd.Index,
        folds: list[list[int]],
        externally_fitted: bool,
        n_removed_folds: int,
        index_to_skip: list[int],
        initial_train_size_as_int: int
    ) -> None:
        """
        Print information about folds.

        Parameters
        ----------
        index : pandas Index
            Index of the time series data.
        folds : list
            A list of lists containing the indices (position) for each fold.
        externally_fitted : bool
            Whether an already trained forecaster is to be used.
        n_removed_folds : int
            Number of folds removed.
        index_to_skip : list
            Indexes of folds to skip.
        initial_train_size_as_int : int
            Resolved integer position of `initial_train_size`.

        Returns
        -------
        None

        """

        print("Information of folds")
        print("--------------------")
        if externally_fitted:
            print(
                f"An already trained forecaster is to be used. Window size: "
                f"{self.window_size}"
            )
        else:
            print(
                f"Number of observations used for initial training: "
                f"{initial_train_size_as_int}"
            )
        print(
            f"Number of observations used for backtesting: "
            f"{len(index) - initial_train_size_as_int}"
        )
        print(f"    Number of folds: {len(folds)}")
        print(
            f"    Number skipped folds: "
            f"{len(index_to_skip)} {index_to_skip if index_to_skip else ''}"
        )
        print(f"    Number of steps per fold: {self.steps}")
        if self.steps != self.fold_stride:
            print(f"    Number of steps to the next fold (fold stride): {self.fold_stride}")
        print(
            f"    Number of steps to exclude between last observed data "
            f"(last window) and predictions (gap): {self.gap}"
        )
        if n_removed_folds > 0:
            print(
                f"    The last {n_removed_folds} fold(s) have been excluded "
                f"because they were incomplete."
            )

        if len(folds[-1][4]) < self.steps:
            print(f"    Last fold only includes {len(folds[-1][4])} observations.")

        print("")

        for i, fold in enumerate(folds):
            is_fold_skipped   = i in index_to_skip
            has_training      = fold[-1] if i != 0 else True
            training_start    = (
                index[fold[1][0]] if fold[1] is not None else None
            )
            training_end      = index[fold[1][-1]] if fold[1] is not None else None
            training_length   = (
                len(fold[1]) if fold[1] is not None else 0
            )
            validation_start  = index[fold[4][0]]
            validation_end    = index[fold[4][-1]]
            validation_length = len(fold[4])

            print(f"Fold: {i}")
            if is_fold_skipped:
                print("    Fold skipped")
            elif not externally_fitted and has_training:
                print(
                    f"    Training:   {training_start} -- {training_end}  "
                    f"(n={training_length})"
                )
                print(
                    f"    Validation: {validation_start} -- {validation_end}  "
                    f"(n={validation_length})"
                )
            else:
                print("    Training:   No training in this fold")
                print(
                    f"    Validation: {validation_start} -- {validation_end}  "
                    f"(n={validation_length})"
                )

        print("")
