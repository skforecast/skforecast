################################################################################
#                     skforecast.model_selection._search                       #
#                                                                              #
# This work by skforecast team is licensed under the BSD 3-Clause License.     #
################################################################################


from __future__ import annotations
import os
import logging
from typing import Callable
import warnings
from copy import deepcopy
import numpy as np
import pandas as pd
from tqdm.auto import tqdm
import optuna
from optuna.samplers import TPESampler
from optuna.trial import TrialState
from sklearn.model_selection import ParameterGrid
from ..model_selection._split import TimeSeriesFold, OneStepAheadFold
from ..model_selection._validation import (
    backtesting_forecaster,
    backtesting_forecaster_multiseries,
    backtesting_foundation,
    backtesting_stats
)
from ..metrics import add_y_train_argument, _get_metric
from ..model_selection._utils import (
    check_model_selection_forecaster,
    check_one_step_ahead_input,
    initialize_lags_grid,
    _initialize_levels_model_selection_multiseries,
    _train_test_split_one_step_ahead_search,
    _calculate_metrics_one_step_ahead,
    _predict_and_calculate_metrics_one_step_ahead_multiseries,
    _make_lags_hashable,
    _get_search_direction,
    _check_study_direction,
    _select_metrics_search_multiseries,
    _check_metric_names_search,
    _get_n_evaluated_search_multiseries,
    _warn_n_evaluated_search,
    _n_evaluated_covers_levels_not_predicted,
    _sample_param_grid,
    _drop_series_too_short_refit,
    _SearchWarnings,
    _skip_trial,
    _check_trial_metric,
    _check_search_has_results,
    _check_study_has_results,
    _warn_n_jobs_study_optimize,
    _optimize_study,
    select_n_jobs_backtesting,
    N_EVALUATED_NAME,
    LEVELS_NOT_PREDICTED_WARNING
)
from ..exceptions import MissingValuesWarning
from ..foundation._utils import check_past_only_exog_names
from ..utils import (
    initialize_lags, 
    date_to_index_position, 
    check_preprocess_series,
    check_preprocess_exog_multiseries,
    manage_warnings,
    deepcopy_forecaster,
    _get_estimator_categorical_set_params,
    _resolve_n_jobs,
    _restore_estimator_categorical_set_params
)


def grid_search_forecaster(
    forecaster: object,
    y: pd.Series,
    cv: TimeSeriesFold | OneStepAheadFold,
    param_grid: dict,
    metric: str | Callable | list[str | Callable],
    exog: pd.Series | pd.DataFrame | None = None,
    lags_grid: (
        list[int | list[int] | np.ndarray | range | None]
        | dict[str, int | list[int] | np.ndarray | range | None]
        | None
    ) = None,
    return_best: bool = True,
    n_jobs: int | str = 'auto',
    verbose: bool = False,
    show_progress: bool = True,
    suppress_warnings: bool = False,
    output_file: str | None = None
) -> pd.DataFrame:
    """
    Exhaustive search over specified parameter values for a Forecaster object.
    Validation is done using time series backtesting.
    
    Parameters
    ----------
    forecaster : ForecasterRecursive, ForecasterDirect, ForecasterRecursiveClassifier
        Forecaster model.
    y : pandas Series
        Training time series.
    cv : TimeSeriesFold, OneStepAheadFold
        TimeSeriesFold or OneStepAheadFold object with the information needed to split
        the data into folds. With a `TimeSeriesFold`, its `window_size` is taken
        from the forecaster; with a `OneStepAheadFold`, only its `initial_train_size`
        is used. The object passed is not modified.
    param_grid : dict
        Dictionary with parameters names (`str`) as keys and lists of parameter
        settings to try as values.
    metric : str, Callable, list
        Metric used to quantify the goodness of fit of the model.
        
        - If `string`: name of the metric, for example `'mean_absolute_error'`
        or `'root_mean_squared_error'`. All accepted names are listed in
        https://skforecast.org/latest/user_guides/metrics.html.
        - If `Callable`: Function with arguments `y_true`, `y_pred` and `y_train`
        (Optional) that returns a float. `y_train` is the series before the
        first forecast origin. `mean_absolute_scaled_error` and
        `root_mean_squared_scaled_error` scale the error of each prediction
        with the one-step naive forecast over the observations before its own
        forecast origin, the same for every forecaster.
        - If `list`: List containing multiple strings and/or Callables.

        The first metric ranks the candidates. Scikit-learn metrics ending in
        `_score` are maximized and those ending in `_error`, `_loss` or
        `_deviance` are minimized. Other functions are minimized in regression
        and maximized in classification, unless their attribute
        `greater_is_better` is set (`True` or `False`).
    exog : pandas Series, pandas DataFrame, default None
        Exogenous variable/s included as predictor/s. Must have the same
        number of observations as `y` and should be aligned so that y[i] is
        regressed on exog[i].
    lags_grid : list, dict, default None
        Lists of lags to try, containing int, lists, numpy ndarray, range
        objects or `None`. A `None` element evaluates the forecaster without
        lags, using only its `window_features` (a `ValueError` is raised if
        it has none). If `dict`, the keys are used as labels in the `results`
        DataFrame, and the values are used as the lists of lags to try. If
        `None`, the lags of the forecaster are used.
    return_best : bool, default True
        Refit the `forecaster` using the best found parameters on the whole data.
    n_jobs : int, 'auto', default 'auto'
        The number of jobs to run in parallel, never more than the number of
        folds. If negative, the rule of joblib is used: `cpu_count() + 1 + n_jobs`
        jobs (`-1` uses all the cores, `-2` all but one), at least 1. It cannot be
        `0`. If 'auto', `n_jobs` is set using the function
        skforecast.model_selection._utils.select_n_jobs_backtesting. Ignored for
        `OneStepAheadFold`.
    verbose : bool, default False
        Print number of folds used for cv or backtesting.
    show_progress : bool, default True
        Whether to show a progress bar.
    suppress_warnings : bool, default False
        If `True`, skforecast warnings will be suppressed during the hyperparameter 
        search. See skforecast.exceptions.warn_skforecast_categories for more
        information.
        Otherwise, the warnings of the candidates are shown once, at the end
        of the search, with the number of candidates in which they are
        raised. The candidates skipped because they raise an error are always
        reported, in a single warning.
    output_file : str, default None
        Specifies the filename or full path where the results should be saved. 
        The results will be saved in a tab-separated values (TSV) format. If 
        `None`, the results will not be saved to a file.

    Returns
    -------
    results : pandas DataFrame
        Results for each combination of parameters.
        A `ValueError` is raised if no candidate can be evaluated, or if the first
        metric is NaN in all of them.

        - column lags: lags configuration for each iteration.
        - column lags_label: descriptive label or alias for the lags.
        - column params: parameters configuration for each iteration.
        - column metric: metric value estimated for each iteration.
        - column n_evaluated: number of points that enter the metrics of each
        iteration (true value and prediction not missing). A
        `MissingValuesWarning` is raised at the end of the search if some
        iterations evaluate less than 95% of the points of the most complete
        one, whose metrics are not comparable (with a `OneStepAheadFold`, when
        `dropna_from_series=True` drops rows with missing values).
        - additional n columns with param = value.
    
    """
    
    check_model_selection_forecaster(
        forecaster    = forecaster,
        function_name = 'grid_search_forecaster'
    )

    param_grid = list(ParameterGrid(param_grid))

    results = _evaluate_grid_hyperparameters(
                  forecaster        = forecaster,
                  y                 = y,
                  cv                = cv,
                  param_grid        = param_grid,
                  metric            = metric,
                  exog              = exog,
                  lags_grid         = lags_grid,
                  return_best       = return_best,
                  n_jobs            = n_jobs,
                  verbose           = verbose,
                  show_progress     = show_progress,
                  suppress_warnings = suppress_warnings,
                  output_file       = output_file
              )

    return results


def random_search_forecaster(
    forecaster: object,
    y: pd.Series,
    cv: TimeSeriesFold | OneStepAheadFold,
    param_distributions: dict,
    metric: str | Callable | list[str | Callable],
    exog: pd.Series | pd.DataFrame | None = None,
    lags_grid: (
        list[int | list[int] | np.ndarray | range | None]
        | dict[str, int | list[int] | np.ndarray | range | None]
        | None
    ) = None,
    n_iter: int = 10,
    random_state: int = 123,
    return_best: bool = True,
    n_jobs: int | str = 'auto',
    verbose: bool = False,
    show_progress: bool = True,
    suppress_warnings: bool = False,
    output_file: str | None = None
) -> pd.DataFrame:
    """
    Random search over specified parameter values or distributions for a Forecaster 
    object. Validation is done using time series backtesting.
    
    Parameters
    ----------
    forecaster : ForecasterRecursive, ForecasterDirect, ForecasterRecursiveClassifier
        Forecaster model.
    y : pandas Series
        Training time series.
    cv : TimeSeriesFold, OneStepAheadFold
        TimeSeriesFold or OneStepAheadFold object with the information needed to split
        the data into folds. With a `TimeSeriesFold`, its `window_size` is taken
        from the forecaster; with a `OneStepAheadFold`, only its `initial_train_size`
        is used. The object passed is not modified.
    param_distributions : dict
        Dictionary with parameters names (`str`) as keys and 
        distributions or lists of parameters to try.
    metric : str, Callable, list
        Metric used to quantify the goodness of fit of the model.
        
        - If `string`: name of the metric, for example `'mean_absolute_error'`
        or `'root_mean_squared_error'`. All accepted names are listed in
        https://skforecast.org/latest/user_guides/metrics.html.
        - If `Callable`: Function with arguments `y_true`, `y_pred` and `y_train`
        (Optional) that returns a float. `y_train` is the series before the
        first forecast origin. `mean_absolute_scaled_error` and
        `root_mean_squared_scaled_error` scale the error of each prediction
        with the one-step naive forecast over the observations before its own
        forecast origin, the same for every forecaster.
        - If `list`: List containing multiple strings and/or Callables.

        The first metric ranks the candidates. Scikit-learn metrics ending in
        `_score` are maximized and those ending in `_error`, `_loss` or
        `_deviance` are minimized. Other functions are minimized in regression
        and maximized in classification, unless their attribute
        `greater_is_better` is set (`True` or `False`).
    exog : pandas Series, pandas DataFrame, default None
        Exogenous variable/s included as predictor/s. Must have the same
        number of observations as `y` and should be aligned so that y[i] is
        regressed on exog[i]. 
    lags_grid : list, dict, default None
        Lists of lags to try, containing int, lists, numpy ndarray, range
        objects or `None`. A `None` element evaluates the forecaster without
        lags, using only its `window_features` (a `ValueError` is raised if
        it has none). If `dict`, the keys are used as labels in the `results`
        DataFrame, and the values are used as the lists of lags to try. If
        `None`, the lags of the forecaster are used.
    n_iter : int, default 10
        Number of parameter settings that are sampled per lags configuration. 
        n_iter trades off runtime vs quality of the solution.
    random_state : int, default 123
        Sets a seed to the random sampling for reproducible output.
    return_best : bool, default True
        Refit the `forecaster` using the best found parameters on the whole data.
    n_jobs : int, 'auto', default 'auto'
        The number of jobs to run in parallel, never more than the number of
        folds. If negative, the rule of joblib is used: `cpu_count() + 1 + n_jobs`
        jobs (`-1` uses all the cores, `-2` all but one), at least 1. It cannot be
        `0`. If 'auto', `n_jobs` is set using the function
        skforecast.model_selection._utils.select_n_jobs_backtesting. Ignored for
        `OneStepAheadFold`.
    verbose : bool, default False
        Print number of folds used for cv or backtesting.
    show_progress : bool, default True
        Whether to show a progress bar.
    suppress_warnings : bool, default False
        If `True`, skforecast warnings will be suppressed during the hyperparameter 
        search. See skforecast.exceptions.warn_skforecast_categories for more
        information.
        Otherwise, the warnings of the candidates are shown once, at the end
        of the search, with the number of candidates in which they are
        raised. The candidates skipped because they raise an error are always
        reported, in a single warning.
    output_file : str, default None
        Specifies the filename or full path where the results should be saved. 
        The results will be saved in a tab-separated values (TSV) format. If 
        `None`, the results will not be saved to a file.

    Returns
    -------
    results : pandas DataFrame
        Results for each combination of parameters.
        A `ValueError` is raised if no candidate can be evaluated, or if the first
        metric is NaN in all of them.

        - column lags: lags configuration for each iteration.
        - column lags_label: descriptive label or alias for the lags.
        - column params: parameters configuration for each iteration.
        - column metric: metric value estimated for each iteration.
        - column n_evaluated: number of points that enter the metrics of each
        iteration (true value and prediction not missing). A
        `MissingValuesWarning` is raised at the end of the search if some
        iterations evaluate less than 95% of the points of the most complete
        one, whose metrics are not comparable (with a `OneStepAheadFold`, when
        `dropna_from_series=True` drops rows with missing values).
        - additional n columns with param = value.
    
    """

    check_model_selection_forecaster(
        forecaster    = forecaster,
        function_name = 'random_search_forecaster'
    )

    param_grid = _sample_param_grid(
                     param_distributions = param_distributions,
                     n_iter              = n_iter,
                     random_state        = random_state,
                     grid_search_name    = 'grid_search_forecaster',
                     lags_grid           = lags_grid is not None
                 )

    results = _evaluate_grid_hyperparameters(
                  forecaster        = forecaster,
                  y                 = y,
                  cv                = cv,
                  param_grid        = param_grid,
                  metric            = metric,
                  exog              = exog,
                  lags_grid         = lags_grid,
                  return_best       = return_best,
                  n_jobs            = n_jobs,
                  verbose           = verbose,
                  show_progress     = show_progress,
                  suppress_warnings = suppress_warnings,
                  output_file       = output_file
              )

    return results


@manage_warnings
def _evaluate_grid_hyperparameters(
    forecaster: object,
    y: pd.Series,
    cv: TimeSeriesFold | OneStepAheadFold,
    param_grid: dict,
    metric: str | Callable | list[str | Callable],
    exog: pd.Series | pd.DataFrame | None = None,
    lags_grid: (
        list[int | list[int] | np.ndarray | range | None]
        | dict[str, int | list[int] | np.ndarray | range | None]
        | None
    ) = None,
    return_best: bool = True,
    n_jobs: int | str = 'auto',
    verbose: bool = False,
    show_progress: bool = True,
    suppress_warnings: bool = False,
    output_file: str | None = None
) -> pd.DataFrame:
    """
    Evaluate parameter values for a Forecaster object.
    
    Parameters
    ----------
    forecaster : ForecasterRecursive, ForecasterDirect, ForecasterRecursiveClassifier
        Forecaster model.
    y : pandas Series
        Training time series.
    cv : TimeSeriesFold, OneStepAheadFold
        TimeSeriesFold or OneStepAheadFold object with the information needed to split
        the data into folds. With a `TimeSeriesFold`, its `window_size` is taken
        from the forecaster; with a `OneStepAheadFold`, only its `initial_train_size`
        is used. The object passed is not modified.
    param_grid : dict
        Dictionary with parameters names (`str`) as keys and lists of parameter
        settings to try as values.
    metric : str, Callable, list
        Metric used to quantify the goodness of fit of the model.
        
        - If `string`: name of the metric, for example `'mean_absolute_error'`
        or `'root_mean_squared_error'`. All accepted names are listed in
        https://skforecast.org/latest/user_guides/metrics.html.
        - If `Callable`: Function with arguments `y_true`, `y_pred` and `y_train`
        (Optional) that returns a float. `y_train` is the series before the
        first forecast origin. `mean_absolute_scaled_error` and
        `root_mean_squared_scaled_error` scale the error of each prediction
        with the one-step naive forecast over the observations before its own
        forecast origin, the same for every forecaster.
        - If `list`: List containing multiple strings and/or Callables.

        The first metric ranks the candidates. Scikit-learn metrics ending in
        `_score` are maximized and those ending in `_error`, `_loss` or
        `_deviance` are minimized. Other functions are minimized in regression
        and maximized in classification, unless their attribute
        `greater_is_better` is set (`True` or `False`).
    exog : pandas Series, pandas DataFrame, default None
        Exogenous variable/s included as predictor/s. Must have the same
        number of observations as `y` and should be aligned so that y[i] is
        regressed on exog[i]. 
    lags_grid : list, dict, default None
        Lists of lags to try, containing int, lists, numpy ndarray, range
        objects or `None`. A `None` element evaluates the forecaster without
        lags, using only its `window_features` (a `ValueError` is raised if
        it has none). If `dict`, the keys are used as labels in the `results`
        DataFrame, and the values are used as the lists of lags to try. If
        `None`, the lags of the forecaster are used.
    return_best : bool, default True
        Refit the `forecaster` using the best found parameters on the whole data.
    n_jobs : int, 'auto', default 'auto'
        The number of jobs to run in parallel, never more than the number of
        folds. If negative, the rule of joblib is used: `cpu_count() + 1 + n_jobs`
        jobs (`-1` uses all the cores, `-2` all but one), at least 1. It cannot be
        `0`. If 'auto', `n_jobs` is set using the function
        skforecast.model_selection._utils.select_n_jobs_backtesting. Ignored for
        `OneStepAheadFold`.
    verbose : bool, default False
        Print number of folds used for cv or backtesting.
    show_progress : bool, default True
        Whether to show a progress bar.
    suppress_warnings : bool, default False
        If `True`, skforecast warnings will be suppressed during the hyperparameter 
        search. See skforecast.exceptions.warn_skforecast_categories for more
        information.
        Otherwise, the warnings of the candidates are shown once, at the end
        of the search, with the number of candidates in which they are
        raised. The candidates skipped because they raise an error are always
        reported, in a single warning.
    output_file : str, default None
        Specifies the filename or full path where the results should be saved. 
        The results will be saved in a tab-separated values (TSV) format. If 
        `None`, the results will not be saved to a file.

    Returns
    -------
    results : pandas DataFrame
        Results for each combination of parameters.
        A `ValueError` is raised if no candidate can be evaluated, or if the first
        metric is NaN in all of them.

        - column lags: lags configuration for each iteration.
        - column lags_label: descriptive label or alias for the lags.
        - column params: parameters configuration for each iteration.
        - column metric: metric value estimated for each iteration.
        - column n_evaluated: number of points that enter the metrics of each
        iteration (true value and prediction not missing). A
        `MissingValuesWarning` is raised at the end of the search if some
        iterations evaluate less than 95% of the points of the most complete
        one, whose metrics are not comparable (with a `OneStepAheadFold`, when
        `dropna_from_series=True` drops rows with missing values).
        - additional n columns with param = value.

    """

    if return_best and exog is not None and (len(exog) != len(y)):
        raise ValueError(
            f"`exog` must have same number of samples as `y`. "
            f"length `exog`: ({len(exog)}), length `y`: ({len(y)})"
        )

    forecaster_search = deepcopy_forecaster(forecaster)
    cv_name = type(cv).__name__
    if cv_name not in ['TimeSeriesFold', 'OneStepAheadFold']:
        raise TypeError(
            f"`cv` must be an instance of `TimeSeriesFold` or `OneStepAheadFold`. "
            f"Got {type(cv)}."
        )

    # NOTE: An invalid `n_jobs` would make every candidate fail with the same
    # error, so it is checked once here instead of skipping each candidate.
    # With `OneStepAheadFold`, `n_jobs` is ignored.
    if cv_name == 'TimeSeriesFold' and n_jobs != 'auto':
        _resolve_n_jobs(n_jobs)
    
    if cv_name == 'OneStepAheadFold':

        check_one_step_ahead_input(
            forecaster        = forecaster_search,
            cv                = cv,
            metric            = metric,
            y                 = y,
            exog              = exog,
            show_progress     = show_progress,
            suppress_warnings = suppress_warnings
        )

        initial_train_size = date_to_index_position(
                                 index        = cv._extract_index(y), 
                                 date_input   = cv.initial_train_size, 
                                 method       = 'validation',
                                 date_literal = 'initial_train_size'
                             )

    if not isinstance(metric, list):
        metric = [metric] 
    metric = [
        _get_metric(metric=m)
        if isinstance(m, str)
        else add_y_train_argument(m) 
        for m in metric
    ]
    metric_names = [(m if isinstance(m, str) else m.__name__) for m in metric]
    _check_metric_names_search(metric_names=metric_names)
    metric_dict = {metric_name: [] for metric_name in metric_names}

    lags_grid, lags_label = initialize_lags_grid(forecaster_search, lags_grid)
    if verbose:
        print(f"Number of models compared: {len(param_grid) * len(lags_grid)}.")

    if show_progress:
        lags_grid_tqdm = tqdm(lags_grid.items(), desc='lags grid', position=0)  # ncols=90
    else:
        lags_grid_tqdm = lags_grid.items()
    
    if output_file is not None and os.path.isfile(output_file):
        os.remove(output_file)

    # NOTE: The warnings of the candidates and of the refit are collected and
    # shown once at the end of the search, see `_SearchWarnings`.
    search_warnings = _SearchWarnings(n_candidates=len(param_grid) * len(lags_grid))
    with search_warnings:

        candidate = 0
        lags_list = []
        lags_label_list = []
        params_list = []
        n_evaluated_list = []
        for lags_k, lags_v in lags_grid_tqdm:
        
            search_warnings.set_candidate(None)
            forecaster_search.set_lags(lags_v)
            lags_v = (
                forecaster_search.lags.copy()
                if forecaster_search.lags is not None
                else None
            )
            if lags_label == 'values':
                lags_k = lags_v

            # NOTE: With a `OneStepAheadFold`, the split is shared by the
            # candidates of the same lags. If it fails, they are skipped.
            split_error = None
            if cv_name == 'OneStepAheadFold':
                try:
                    (
                        X_train,
                        y_train,
                        X_test,
                        y_test,
                        sample_weight,
                        fit_kwargs,
                        test_index
                    ) = _train_test_split_one_step_ahead_search(
                        forecaster         = forecaster_search,
                        cv                 = cv,
                        initial_train_size = initial_train_size,
                        y                  = y,
                        exog               = exog
                    )
                    estimator_cat_params = _get_estimator_categorical_set_params(
                        forecaster_search
                    )
                except Exception as e:
                    split_error = e

            if show_progress:
                param_grid_tqdm = tqdm(param_grid, desc='params grid', position=1, leave=False)
            else:
                param_grid_tqdm = param_grid

            for params in param_grid_tqdm:
                candidate += 1
                search_warnings.set_candidate(candidate)
                if split_error is not None:
                    search_warnings.add_skipped(
                        lags=lags_k, params=params, error=split_error
                    )
                    continue
                try:
                    forecaster_search.set_params(params)
                    if (
                        cv_name == 'OneStepAheadFold'
                        and forecaster_search.categorical_features is not None
                    ):
                        # NOTE: The split configures the categorical features of
                        # the estimator through `set_params`, and the `set_params`
                        # of the forecaster replaces the estimators of
                        # `ForecasterDirect` and `ForecasterDirectMultiVariate`
                        # with clones without that configuration. With
                        # `categorical_features=None` the split configures
                        # nothing, and the candidates can set those parameters.
                        _restore_estimator_categorical_set_params(
                            forecaster_search, estimator_cat_params
                        )
                    if cv_name == 'TimeSeriesFold':

                        # NOTE: `n_jobs='auto'` is resolved with the rules of
                        # each candidate, without the work threshold of a single
                        # backtesting: the workers are started once and reused by
                        # the following candidates. Without refit, the rules
                        # give one job (the folds only predict), except with
                        # `HistGradientBoostingRegressor` and
                        # `CatBoostRegressor`.
                        n_jobs_candidate = (
                            select_n_jobs_backtesting(
                                forecaster=forecaster_search, refit=cv.refit
                            )
                            if n_jobs == 'auto'
                            else n_jobs
                        )
                        metric_values = backtesting_forecaster(
                                            forecaster        = forecaster_search,
                                            y                 = y,
                                            cv                = cv,
                                            metric            = metric,
                                            exog              = exog,
                                            interval          = None,
                                            n_jobs            = n_jobs_candidate,
                                            verbose           = verbose,
                                            show_progress     = False,
                                            suppress_warnings = suppress_warnings
                                        )[0]
                        n_evaluated = int(metric_values.loc[0, N_EVALUATED_NAME])
                        metric_values = metric_values.loc[0, list(metric_dict)].to_list()

                    else:

                        metric_values, n_evaluated = _calculate_metrics_one_step_ahead(
                                                         forecaster    = forecaster_search,
                                                         metrics       = metric,
                                                         X_train       = X_train,
                                                         y_train       = y_train,
                                                         X_test        = X_test,
                                                         y_test        = y_test,
                                                         sample_weight = sample_weight,
                                                         fit_kwargs    = fit_kwargs,
                                                         y             = y,
                                                         test_index    = test_index
                                                     )
                except Exception as e:
                    search_warnings.add_skipped(lags=lags_k, params=params, error=e)
                    continue

                lags_list.append(lags_v)
                lags_label_list.append(lags_k)
                params_list.append(params)
                n_evaluated_list.append(n_evaluated)
                for m, m_value in zip(metric, metric_values):
                    m_name = m if isinstance(m, str) else m.__name__
                    metric_dict[m_name].append(m_value)
        
                if output_file is not None:
                    header = [
                        'lags', 'lags_label', 'params', *metric_dict.keys(),
                        N_EVALUATED_NAME, *params.keys()
                    ]
                    row = [lags_v, lags_k, params, 
                           *metric_values, n_evaluated, *params.values()]
                    if not os.path.isfile(output_file):
                        with open(output_file, 'w', newline='') as f:
                            f.write('\t'.join(header) + '\n')
                            f.write('\t'.join([str(r) for r in row]) + '\n')
                    else:
                        with open(output_file, 'a', newline='') as f:
                            f.write('\t'.join([str(r) for r in row]) + '\n')

    _check_search_has_results(
        metric_values   = metric_dict[metric_names[0]],
        metric_name     = metric_names[0],
        search_warnings = search_warnings,
        n_params        = len(param_grid)
    )

    results = pd.DataFrame({
                  'lags': lags_list,
                  'lags_label': lags_label_list,
                  'params': params_list,
                  **metric_dict,
                  N_EVALUATED_NAME: n_evaluated_list
              })
    
    direction = _get_search_direction(metric=metric[0], forecaster=forecaster_search)
    results = (
        results
        .sort_values(by=list(metric_dict.keys())[0], ascending=direction == 'minimize')
        .reset_index(drop=True)
    )
    results = pd.concat([results, results['params'].apply(pd.Series)], axis=1)

    if return_best:
        
        best_lags = results.loc[0, 'lags']
        best_params = results.loc[0, 'params']
        best_metric = results.loc[0, list(metric_dict.keys())[0]]
        
        # NOTE: Here we use the actual forecaster passed by the user
        forecaster.set_lags(best_lags)
        forecaster.set_params(best_params)

        search_warnings.set_candidate(None)
        with search_warnings:
            forecaster.fit(
                y                         = y,
                exog                      = exog,
                store_in_sample_residuals = True,
                suppress_warnings         = suppress_warnings
            )
        
        if verbose:
            print(
                f"`Forecaster` refitted using the best-found lags and parameters, "
                f"and the whole data set: \n"
                f"  Lags: {best_lags} \n"
                f"  Parameters: {best_params}\n"
                f"  {'Backtesting' if cv_name == 'TimeSeriesFold' else 'One-step-ahead'} "
                f"metric: {best_metric}"
            )

    search_warnings.emit(n_params=len(param_grid))

    _warn_n_evaluated_search(
        n_evaluated   = results[N_EVALUATED_NAME].to_numpy(),
        lags          = results['lags_label'].tolist(),
        candidate_ids = results.index.tolist()
    )

    return results


@manage_warnings
def bayesian_search_forecaster(
    forecaster: object,
    y: pd.Series,
    cv: TimeSeriesFold | OneStepAheadFold,
    search_space: Callable,
    metric: str | Callable | list[str | Callable],
    exog: pd.Series | pd.DataFrame | None = None,
    n_trials: int = 20,
    random_state: int = 123,
    return_best: bool = True,
    n_jobs: int | str = 'auto',
    verbose: bool = False,
    show_progress: bool = True,
    suppress_warnings: bool = False,
    output_file: str | None = None,
    kwargs_create_study: dict | None = None,
    kwargs_study_optimize: dict | None = None
) -> tuple[pd.DataFrame, object]:
    """
    Bayesian search for hyperparameters of a Forecaster object using optuna library.
    
    Parameters
    ----------
    forecaster : ForecasterRecursive, ForecasterDirect, ForecasterRecursiveClassifier
        Forecaster model.
    y : pandas Series
        Training time series.
    cv : TimeSeriesFold, OneStepAheadFold
        TimeSeriesFold or OneStepAheadFold object with the information needed to split
        the data into folds. With a `TimeSeriesFold`, its `window_size` is taken
        from the forecaster; with a `OneStepAheadFold`, only its `initial_train_size`
        is used. The object passed is not modified.
    search_space : Callable (optuna)
        Function with argument `trial` which returns a dictionary with parameters names 
        (`str`) as keys and Trial object from optuna (trial.suggest_float, 
        trial.suggest_int, trial.suggest_categorical) as values.
    metric : str, Callable, list
        Metric used to quantify the goodness of fit of the model.
        
        - If `string`: name of the metric, for example `'mean_absolute_error'`
        or `'root_mean_squared_error'`. All accepted names are listed in
        https://skforecast.org/latest/user_guides/metrics.html.
        - If `Callable`: Function with arguments `y_true`, `y_pred` and `y_train`
        (Optional) that returns a float. `y_train` is the series before the
        first forecast origin. `mean_absolute_scaled_error` and
        `root_mean_squared_scaled_error` scale the error of each prediction
        with the one-step naive forecast over the observations before its own
        forecast origin, the same for every forecaster.
        - If `list`: List containing multiple strings and/or Callables.

        The first metric ranks the candidates. Scikit-learn metrics ending in
        `_score` are maximized and those ending in `_error`, `_loss` or
        `_deviance` are minimized. Other functions are minimized in regression
        and maximized in classification, unless their attribute
        `greater_is_better` is set (`True` or `False`).
    exog : pandas Series, pandas DataFrame, default None
        Exogenous variable/s included as predictor/s. Must have the same
        number of observations as `y` and should be aligned so that y[i] is
        regressed on exog[i].
    n_trials : int, default 20
        Number of parameter settings (configurations) sampled during the search.
        With the default `TPESampler`, the first `n_startup_trials` (10 by
        default) are drawn by random sampling to seed the search, and the TPE
        algorithm only guides sampling from the 11th trial onward. For meaningful
        Bayesian optimization, `n_trials` should therefore be clearly larger than
        10 (for example 30 to 50 or more). This threshold changes if a custom
        sampler with a different `n_startup_trials` is passed in
        `kwargs_create_study`. Larger values increase run time, since each trial
        triggers a full evaluation.
    random_state : int, default 123
        Seed for the `TPESampler` for reproducible output. When a custom sampler
        is passed in `kwargs_create_study`, the seed must be set within that
        sampler. For example `{'sampler': TPESampler(seed=145)}`.
    return_best : bool, default True
        Refit the `forecaster` using the best found parameters on the whole data.
    n_jobs : int, 'auto', default 'auto'
        The number of jobs to run in parallel, never more than the number of
        folds. If negative, the rule of joblib is used: `cpu_count() + 1 + n_jobs`
        jobs (`-1` uses all the cores, `-2` all but one), at least 1. It cannot be
        `0`. If 'auto', `n_jobs` is set using the function
        skforecast.model_selection._utils.select_n_jobs_backtesting. Ignored for
        `OneStepAheadFold`.
    verbose : bool, default False
        Print number of folds used for cv or backtesting.
    show_progress : bool, default True
        Whether to show a progress bar.
    suppress_warnings : bool, default False
        If `True`, skforecast warnings will be suppressed during the hyperparameter 
        search. See skforecast.exceptions.warn_skforecast_categories for more
        information.
        Otherwise, the warnings of the trials are shown once, at the end of
        the search, with the number of trials in which they are raised. The
        trials skipped because they raise an error, or because the first metric
        is NaN, are always reported, in a single warning.
    output_file : str, default None
        Specifies the filename or full path where the optuna logging output
        should be saved. If `None`, logging output will not be redirected to
        a file.
    kwargs_create_study : dict, default None
        Additional keyword arguments (key, value mappings) to pass to optuna.create_study().
        If default, the direction is inferred from the first metric (see
        `metric`), and a `TPESampler(multivariate=True, group=True, seed=random_state)`
        sampler is used during optimization. If `direction` is passed, the order
        of `results` and the parameters selected with `return_best` follow it
        (a warning is raised if it contradicts the direction of the metric).
    kwargs_study_optimize : dict, default None
        Additional keyword arguments (key, value mappings) to pass to study.optimize().
        The trials whose evaluation raises an error, or whose first metric is
        NaN, are marked as failed and skipped, also when `catch` is passed (its
        errors are kept). An error in `search_space` stops the search. `n_jobs`
        is ignored with an `IgnoredArgumentWarning`: the trials are evaluated
        one at a time.

    Returns
    -------
    results : pandas DataFrame
        Results for each combination of parameters.
        A `ValueError` is raised if no trial can be evaluated, or if the first
        metric is NaN in all of them (to inspect the study in that case, pass a
        `storage` in `kwargs_create_study`).

        - column trial_number: optuna trial number for each iteration. Use
          `study.trials[trial_number]` to access the full optuna trial object.
        - column lags: lags configuration for each iteration.
        - column params: parameters configuration for each iteration.
        - column metric: metric value estimated for each iteration.
        - column n_evaluated: number of points that enter the metrics of each
        iteration (true value and prediction not missing). A
        `MissingValuesWarning` is raised at the end of the search if some
        iterations evaluate less than 95% of the points of the most complete
        one, whose metrics are not comparable (with a `OneStepAheadFold`, when
        `dropna_from_series=True` drops rows with missing values).
        - additional n columns with param = value.
    study : optuna Study
        The optuna study object containing all optimization trials. Access the
        best trial via `study.best_trial`.
    
    """

    check_model_selection_forecaster(
        forecaster    = forecaster,
        function_name = 'bayesian_search_forecaster'
    )

    cv_name = type(cv).__name__
    if cv_name not in ['TimeSeriesFold', 'OneStepAheadFold']:
        raise TypeError(
            f"`cv` must be an instance of `TimeSeriesFold` or `OneStepAheadFold`. "
            f"Got {type(cv)}."
        )

    # NOTE: An invalid `n_jobs` would make every candidate fail with the same
    # error, so it is checked once here instead of skipping each candidate.
    # With `OneStepAheadFold`, `n_jobs` is ignored.
    if cv_name == 'TimeSeriesFold' and n_jobs != 'auto':
        _resolve_n_jobs(n_jobs)

    if return_best and exog is not None and (len(exog) != len(y)):
        raise ValueError(
            f"`exog` must have same number of samples as `y`. "
            f"length `exog`: ({len(exog)}), length `y`: ({len(y)})"
        )

    forecaster_search = deepcopy_forecaster(forecaster)
    forecaster_name = type(forecaster_search).__name__

    if cv_name == 'OneStepAheadFold':

        check_one_step_ahead_input(
            forecaster        = forecaster_search,
            cv                = cv,
            metric            = metric,
            y                 = y,
            exog              = exog,
            show_progress     = show_progress,
            suppress_warnings = suppress_warnings
        )

        initial_train_size = date_to_index_position(
                                 index        = cv._extract_index(y), 
                                 date_input   = cv.initial_train_size, 
                                 method       = 'validation',
                                 date_literal = 'initial_train_size'
                             )
    
    if not isinstance(metric, list):
        metric = [metric]
    metric = [
        _get_metric(metric=m)
        if isinstance(m, str)
        else add_y_train_argument(m) 
        for m in metric
    ]
    metric_names = [(m if isinstance(m, str) else m.__name__) for m in metric]
    _check_metric_names_search(metric_names=metric_names)
    metric_dict = {metric_name: [] for metric_name in metric_names}
        
    # Objective function using backtesting_forecaster
    if cv_name == 'TimeSeriesFold':

        def _objective(
            trial,
            search_space      = search_space,
            forecaster_search = forecaster_search,
            y                 = y,
            cv                = cv,
            exog              = exog,
            metric            = metric,
            n_jobs            = n_jobs,
            verbose           = verbose,
            suppress_warnings = suppress_warnings,
        ) -> float:
            
            search_warnings.set_candidate(trial.number)
            sample = search_space(trial)
            if sample.keys() != trial.params.keys():
                raise ValueError(
                    f"`search_space` dict keys must match the names passed to "
                    f"`trial.suggest_*()`.\n"
                    f"  Dict keys    : {list(sample.keys())}\n"
                    f"  Suggest names: {list(trial.params.keys())}"
                )
            sample_params = {k: v for k, v in sample.items() if k != 'lags'}
            forecaster_search.set_params(sample_params)
            if "lags" in sample:
                forecaster_search.set_lags(sample['lags'])

            # NOTE: Same resolution of `n_jobs='auto'` as in grid search.
            n_jobs_candidate = (
                select_n_jobs_backtesting(
                    forecaster=forecaster_search, refit=cv.refit
                )
                if n_jobs == 'auto'
                else n_jobs
            )
            try:
                metrics, _ = backtesting_forecaster(
                                 forecaster        = forecaster_search,
                                 y                 = y,
                                 cv                = cv,
                                 exog              = exog,
                                 metric            = metric,
                                 n_jobs            = n_jobs_candidate,
                                 verbose           = verbose,
                                 show_progress     = False,
                                 suppress_warnings = suppress_warnings
                             )
            except Exception as e:
                raise _skip_trial(search_warnings, trial, error=e) from e
            n_evaluated = int(metrics.loc[0, N_EVALUATED_NAME])
            metrics = metrics.loc[0, list(metric_dict)].to_list()
            
            # Store all metrics in the trial using optuna's user_attrs mechanism.
            for m_name, m_val in zip(metric_dict, metrics):
                trial.set_user_attr(m_name, float(m_val))
            trial.set_user_attr(N_EVALUATED_NAME, n_evaluated)
            _check_trial_metric(
                search_warnings, trial, metric_names[0], metrics[0]
            )

            return metrics[0]
        
    else:

        _SENTINEL = object()
        _MAX_CACHE_SIZE = 10
        _cached_split = {}

        def _objective(
            trial,
            search_space      = search_space,
            forecaster_search = forecaster_search,
            y                 = y,
            cv                = cv,
            exog              = exog,
            metric            = metric
        ) -> float:
            
            search_warnings.set_candidate(trial.number)
            sample = search_space(trial)
            if sample.keys() != trial.params.keys():
                raise ValueError(
                    f"`search_space` dict keys must match the names passed to "
                    f"`trial.suggest_*()`.\n"
                    f"  Dict keys    : {list(sample.keys())}\n"
                    f"  Suggest names: {list(trial.params.keys())}"
                )
            sample_params = {k: v for k, v in sample.items() if k != 'lags'}
            forecaster_search.set_params(sample_params)

            current_lags = sample.get('lags', _SENTINEL)
            if current_lags is not _SENTINEL:
                forecaster_search.set_lags(current_lags)

            # NOTE: The split is cached by lags, also its error. Its warnings
            # are raised outside the trials, so they are shown as they are.
            lags_key = _make_lags_hashable(current_lags, sentinel=_SENTINEL)
            if lags_key not in _cached_split:

                if len(_cached_split) >= _MAX_CACHE_SIZE:
                    _cached_split.pop(next(iter(_cached_split)))

                search_warnings.set_candidate(None)
                try:
                    _cached_split[lags_key] = (
                        *_train_test_split_one_step_ahead_search(
                            forecaster         = forecaster_search,
                            cv                 = cv,
                            initial_train_size = initial_train_size,
                            y                  = y,
                            exog               = exog
                        ),
                        _get_estimator_categorical_set_params(forecaster_search)
                    )
                except Exception as e:
                    _cached_split[lags_key] = e
                finally:
                    search_warnings.set_candidate(trial.number)

            split = _cached_split[lags_key]
            if isinstance(split, Exception):
                raise _skip_trial(search_warnings, trial, error=split) from split
            (
                X_train, y_train, X_test, y_test, sample_weight, fit_kwargs,
                test_index, _estimator_cat_params
            ) = split
            _restore_estimator_categorical_set_params(
                forecaster_search, _estimator_cat_params
            )

            try:
                metrics, n_evaluated = _calculate_metrics_one_step_ahead(
                                           forecaster    = forecaster_search,
                                           metrics       = metric,
                                           X_train       = X_train,
                                           y_train       = y_train,
                                           X_test        = X_test,
                                           y_test        = y_test,
                                           sample_weight = sample_weight,
                                           fit_kwargs    = fit_kwargs,
                                           y             = y,
                                           test_index    = test_index
                                       )
            except Exception as e:
                raise _skip_trial(search_warnings, trial, error=e) from e

            # Store all metrics in the trial using optuna's user_attrs mechanism.
            for m_name, m_val in zip(metric_dict, metrics):
                trial.set_user_attr(m_name, float(m_val))
            trial.set_user_attr(N_EVALUATED_NAME, n_evaluated)
            _check_trial_metric(
                search_warnings, trial, metric_names[0], metrics[0]
            )

            return metrics[0]

    kwargs_create_study = kwargs_create_study.copy() if kwargs_create_study is not None else {}
    if 'direction' not in kwargs_create_study.keys():
        kwargs_create_study['direction'] = _get_search_direction(
            metric=metric[0], forecaster=forecaster_search
        )
    if 'sampler' not in kwargs_create_study:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                'ignore',
                message='.*multivariate.*|.*group.*'
            )
            kwargs_create_study['sampler'] = TPESampler(
                multivariate=True, group=True, seed=random_state
            )

    kwargs_study_optimize = kwargs_study_optimize.copy() if kwargs_study_optimize is not None else {}
    _warn_n_jobs_study_optimize(kwargs_study_optimize)
    if show_progress:
        kwargs_study_optimize['show_progress_bar'] = True
    else:
        kwargs_study_optimize.setdefault('show_progress_bar', False)

    if output_file is not None:
        # Redirect optuna logging to file
        optuna.logging.disable_default_handler()
        logger = logging.getLogger('optuna')
        logger.setLevel(logging.INFO)
        for handler in logger.handlers.copy():
            if isinstance(handler, logging.StreamHandler):
                logger.removeHandler(handler)
        handler = logging.FileHandler(output_file, mode="w")
        logger.addHandler(handler)
    else:
        logging.getLogger("optuna").setLevel(logging.WARNING)
        optuna.logging.disable_default_handler()

    study = optuna.create_study(**kwargs_create_study)
    direction = _check_study_direction(study=study, metric=metric[0])

    # NOTE: The warnings of the trials and of the refit are collected and
    # shown once at the end of the search, see `_SearchWarnings`. A study
    # loaded from storage can have trials of previous calls.
    search_warnings = _SearchWarnings(n_candidates=n_trials, candidate_name='trial')
    n_trials_previous = len(study.trials)
    try:
        with search_warnings:
            _optimize_study(
                study                 = study,
                objective             = _objective,
                n_trials              = n_trials,
                kwargs_study_optimize = kwargs_study_optimize,
                filter_logs           = output_file is None
            )
    finally:
        if output_file is not None:
            handler.close()
            logger.removeHandler(handler)

    _check_study_has_results(
        study             = study,
        metric_name       = metric_names[0],
        search_warnings   = search_warnings,
        n_trials_previous = n_trials_previous
    )

    lags_list = []
    params_list = []
    trial_number_list = []
    n_evaluated_list = []
    for trial in study.get_trials(states=[TrialState.COMPLETE]):
        estimator_params = {k: v for k, v in trial.params.items() if k != 'lags'}
        lags = trial.params.get('lags', forecaster_search.lags)
        params_list.append(estimator_params)
        lags_list.append(initialize_lags(forecaster_name=forecaster_name, lags=lags)[0])
        trial_number_list.append(trial.number)
        for m_name in metric_dict:
            metric_dict[m_name].append(trial.user_attrs[m_name])
        # NOTE: NaN for the trials of a study loaded from storage, run with a
        # previous version without `n_evaluated`.
        n_evaluated_list.append(trial.user_attrs.get(N_EVALUATED_NAME, np.nan))

    results = pd.DataFrame({
                  'trial_number': trial_number_list,
                  'lags': lags_list,
                  'params': params_list,
                  **metric_dict,
                  N_EVALUATED_NAME: n_evaluated_list
              })
    
    results = (
        results
        .sort_values(by=list(metric_dict.keys())[0], ascending=direction == 'minimize')
        .reset_index(drop=True)
    )
    results = pd.concat([results, results['params'].apply(pd.Series)], axis=1)
    
    if return_best:
        
        best_lags = results.loc[0, 'lags']
        best_params = results.loc[0, 'params']
        best_metric = results.loc[0, list(metric_dict.keys())[0]]
        
        # NOTE: Here we use the actual forecaster passed by the user
        forecaster.set_lags(best_lags)
        forecaster.set_params(best_params)

        search_warnings.set_candidate(None)
        with search_warnings:
            forecaster.fit(
                y                         = y,
                exog                      = exog,
                store_in_sample_residuals = True,
                suppress_warnings         = suppress_warnings
            )
        
        if verbose:
            print(
                f"`Forecaster` refitted using the best-found lags and parameters, "
                f"and the whole data set: \n"
                f"  Lags: {best_lags} \n"
                f"  Parameters: {best_params}\n"
                f"  {'Backtesting' if cv_name == 'TimeSeriesFold' else 'One-step-ahead'} "
                f"metric: {best_metric}"
            )

    search_warnings.emit(n_candidates=len(study.trials) - n_trials_previous)

    # NOTE: Only the trials run in this call, a study loaded from storage
    # (`load_if_exists`) can have others, without `n_evaluated`.
    results_trials = results.loc[results['trial_number'] >= n_trials_previous]
    _warn_n_evaluated_search(
        n_evaluated    = results_trials[N_EVALUATED_NAME].to_numpy(),
        lags           = results_trials['lags'].tolist(),
        candidate_ids  = results_trials['trial_number'].tolist(),
        candidate_name = 'trial',
        best_is_first  = len(results_trials) > 0 and results_trials.index[0] == 0
    )

    return results, study


def grid_search_forecaster_multiseries(
    forecaster: object,
    series: pd.DataFrame | dict[str, pd.Series | pd.DataFrame],
    cv: TimeSeriesFold | OneStepAheadFold,
    param_grid: dict,
    metric: str | Callable | list[str | Callable],
    aggregate_metric: str | list[str] | None = None,
    levels: str | list[str] | None = None,
    exog: pd.Series | pd.DataFrame | dict[str, pd.Series | pd.DataFrame] | None = None,
    lags_grid: (
        list[int | list[int] | np.ndarray | range | None]
        | dict[str, int | list[int] | np.ndarray | range | None]
        | None
    ) = None,
    return_best: bool = True,
    n_jobs: int | str = 'auto',
    verbose: bool = False,
    show_progress: bool = True,
    suppress_warnings: bool = False,
    output_file: str | None = None
) -> pd.DataFrame:
    """
    Exhaustive search over specified parameter values for a Forecaster object.
    Validation is done using multi-series backtesting.
    
    Parameters
    ----------
    forecaster : ForecasterRecursiveMultiSeries, ForecasterDirectMultiVariate, ForecasterRnn
        Forecaster model.
    series : pandas DataFrame, dict
        Training time series.
    cv : TimeSeriesFold, OneStepAheadFold
        TimeSeriesFold or OneStepAheadFold object with the information needed to split
        the data into folds. With a `TimeSeriesFold`, its `window_size` is taken
        from the forecaster; with a `OneStepAheadFold`, only its `initial_train_size`
        is used. The object passed is not modified.
    param_grid : dict
        Dictionary with parameters names (`str`) as keys and lists of parameter
        settings to try as values.
    metric : str, Callable, list
        Metric used to quantify the goodness of fit of the model.
        
        - If `string`: name of the metric, for example `'mean_absolute_error'`
        or `'root_mean_squared_error'`. All accepted names are listed in
        https://skforecast.org/latest/user_guides/metrics.html.
        - If `Callable`: Function with arguments `y_true`, `y_pred` and `y_train`
        (Optional) that returns a float. `y_train` is the series before the
        first forecast origin. `mean_absolute_scaled_error` and
        `root_mean_squared_scaled_error` scale the error of each prediction
        with the one-step naive forecast over the observations before its own
        forecast origin, the same for every forecaster.
        - If `list`: List containing multiple strings and/or Callables.

        The first metric ranks the candidates. Scikit-learn metrics ending in
        `_score` are maximized and those ending in `_error`, `_loss` or
        `_deviance` are minimized. Other functions are minimized in regression
        and maximized in classification, unless their attribute
        `greater_is_better` is set (`True` or `False`).
    aggregate_metric : str, list, default None
        Aggregation method/s used to combine the metric/s of all levels (series)
        when multiple levels are predicted. If list, the first aggregation method
        is used to select the best parameters. If `None`,
        `['weighted_average', 'average', 'pooling']` is used.

        - 'average': the average (arithmetic mean) of all levels.
        - 'weighted_average': the average of the metrics weighted by the number of
        points of each level that enter each metric.
        - 'pooling': the values of all levels are pooled and then the metric is
        calculated.
    levels : str, list, default None
        level (`str`) or levels (`list`) at which the forecaster is optimized. 
        If `None`, all levels are taken into account.
    exog : pandas Series, pandas DataFrame, dict, default None
        Exogenous variables.
    lags_grid : list, dict, default None
        Lists of lags to try, containing int, lists, numpy ndarray, range
        objects or `None`. A `None` element evaluates the forecaster without
        lags, using only its `window_features` (a `ValueError` is raised if
        it has none). If `dict`, the keys are used as labels in the `results`
        DataFrame, and the values are used as the lists of lags to try. If
        `None`, the lags of the forecaster are used.
    return_best : bool, default True
        Refit the `forecaster` using the best found parameters on the whole data.
    n_jobs : int, 'auto', default 'auto'
        The number of jobs to run in parallel, never more than the number of
        folds. If negative, the rule of joblib is used: `cpu_count() + 1 + n_jobs`
        jobs (`-1` uses all the cores, `-2` all but one), at least 1. It cannot be
        `0`. If 'auto', `n_jobs` is set using the function
        skforecast.model_selection._utils.select_n_jobs_backtesting. Ignored for
        `OneStepAheadFold`.
    verbose : bool, default False
        Print number of folds used for cv or backtesting.
    show_progress : bool, default True
        Whether to show a progress bar.
    suppress_warnings: bool, default False
        If `True`, skforecast warnings will be suppressed during the hyperparameter 
        search. See skforecast.exceptions.warn_skforecast_categories for more
        information.
        Otherwise, the warnings of the candidates are shown once, at the end
        of the search, with the number of candidates in which they are
        raised. The candidates skipped because they raise an error are always
        reported, in a single warning.
    output_file : str, default None
        Specifies the filename or full path where the results should be saved. 
        The results will be saved in a tab-separated values (TSV) format. If 
        `None`, the results will not be saved to a file.

    Returns
    -------
    results : pandas DataFrame
        Results for each combination of parameters.
        A `ValueError` is raised if no candidate can be evaluated, or if the first
        metric is NaN in all of them.

        - column levels: levels configuration for each iteration.
        - column lags: lags configuration for each iteration.
        - column lags_label: descriptive label or alias for the lags.
        - column params: parameters configuration for each iteration.
        - column metric: metric value estimated for each iteration. The resulting 
        metric will be the average of the optimization of all levels.
        - column n_evaluated: number of points that enter the metrics of each
        iteration (true value and prediction not missing), summed over the
        levels. A `MissingValuesWarning` is raised at the end of the search if
        some iterations evaluate less than 95% of the points of the most
        complete one, whose metrics are not comparable.
        - additional n columns with param = value.
    
    """

    check_model_selection_forecaster(
        forecaster    = forecaster,
        function_name = 'grid_search_forecaster_multiseries'
    )

    param_grid = list(ParameterGrid(param_grid))

    results = _evaluate_grid_hyperparameters_multiseries(
                  forecaster        = forecaster,
                  series            = series,
                  cv                = cv,
                  param_grid        = param_grid,
                  metric            = metric,
                  aggregate_metric  = aggregate_metric,
                  levels            = levels,
                  exog              = exog,
                  lags_grid         = lags_grid,
                  n_jobs            = n_jobs,
                  return_best       = return_best,
                  verbose           = verbose,
                  show_progress     = show_progress,
                  suppress_warnings = suppress_warnings,
                  output_file       = output_file
              )

    return results


def random_search_forecaster_multiseries(
    forecaster: object,
    series: pd.DataFrame | dict[str, pd.Series | pd.DataFrame],
    cv: TimeSeriesFold | OneStepAheadFold,
    param_distributions: dict,
    metric: str | Callable | list[str | Callable],
    aggregate_metric: str | list[str] | None = None,
    levels: str | list[str] | None = None,
    exog: pd.Series | pd.DataFrame | dict[str, pd.Series | pd.DataFrame] | None = None,
    lags_grid: (
        list[int | list[int] | np.ndarray | range | None]
        | dict[str, int | list[int] | np.ndarray | range | None]
        | None
    ) = None,
    n_iter: int = 10,
    random_state: int = 123,
    return_best: bool = True,
    n_jobs: int | str = 'auto',
    verbose: bool = False,
    show_progress: bool = True,
    suppress_warnings: bool = False,
    output_file: str | None = None
) -> pd.DataFrame:
    """
    Random search over specified parameter values or distributions for a Forecaster 
    object. Validation is done using multi-series backtesting.
    
    Parameters
    ----------
    forecaster : ForecasterRecursiveMultiSeries, ForecasterDirectMultiVariate, ForecasterRnn
        Forecaster model.
    series : pandas DataFrame, dict
        Training time series.
    cv : TimeSeriesFold, OneStepAheadFold
        TimeSeriesFold or OneStepAheadFold object with the information needed to split
        the data into folds. With a `TimeSeriesFold`, its `window_size` is taken
        from the forecaster; with a `OneStepAheadFold`, only its `initial_train_size`
        is used. The object passed is not modified.
    param_distributions : dict
        Dictionary with parameters names (`str`) as keys and distributions or 
        lists of parameters to try.
    metric : str, Callable, list
        Metric used to quantify the goodness of fit of the model.
        
        - If `string`: name of the metric, for example `'mean_absolute_error'`
        or `'root_mean_squared_error'`. All accepted names are listed in
        https://skforecast.org/latest/user_guides/metrics.html.
        - If `Callable`: Function with arguments `y_true`, `y_pred` and `y_train`
        (Optional) that returns a float. `y_train` is the series before the
        first forecast origin. `mean_absolute_scaled_error` and
        `root_mean_squared_scaled_error` scale the error of each prediction
        with the one-step naive forecast over the observations before its own
        forecast origin, the same for every forecaster.
        - If `list`: List containing multiple strings and/or Callables.

        The first metric ranks the candidates. Scikit-learn metrics ending in
        `_score` are maximized and those ending in `_error`, `_loss` or
        `_deviance` are minimized. Other functions are minimized in regression
        and maximized in classification, unless their attribute
        `greater_is_better` is set (`True` or `False`).
    aggregate_metric : str, list, default None
        Aggregation method/s used to combine the metric/s of all levels (series)
        when multiple levels are predicted. If list, the first aggregation method
        is used to select the best parameters. If `None`,
        `['weighted_average', 'average', 'pooling']` is used.

        - 'average': the average (arithmetic mean) of all levels.
        - 'weighted_average': the average of the metrics weighted by the number of
        points of each level that enter each metric.
        - 'pooling': the values of all levels are pooled and then the metric is
        calculated.
    levels : str, list, default None
        level (`str`) or levels (`list`) at which the forecaster is optimized. 
        If `None`, all levels are taken into account.
    exog : pandas Series, pandas DataFrame, dict, default None
        Exogenous variables.
    lags_grid : list, dict, default None
        Lists of lags to try, containing int, lists, numpy ndarray, range
        objects or `None`. A `None` element evaluates the forecaster without
        lags, using only its `window_features` (a `ValueError` is raised if
        it has none). If `dict`, the keys are used as labels in the `results`
        DataFrame, and the values are used as the lists of lags to try. If
        `None`, the lags of the forecaster are used.
    n_iter : int, default 10
        Number of parameter settings that are sampled per lags configuration. 
        n_iter trades off runtime vs quality of the solution.
    random_state : int, default 123
        Sets a seed to the random sampling for reproducible output.
    return_best : bool, default True
        Refit the `forecaster` using the best found parameters on the whole data.
    n_jobs : int, 'auto', default 'auto'
        The number of jobs to run in parallel, never more than the number of
        folds. If negative, the rule of joblib is used: `cpu_count() + 1 + n_jobs`
        jobs (`-1` uses all the cores, `-2` all but one), at least 1. It cannot be
        `0`. If 'auto', `n_jobs` is set using the function
        skforecast.model_selection._utils.select_n_jobs_backtesting. Ignored for
        `OneStepAheadFold`.
    verbose : bool, default False
        Print number of folds used for cv or backtesting.
    show_progress : bool, default True
        Whether to show a progress bar.
    suppress_warnings: bool, default False
        If `True`, skforecast warnings will be suppressed during the hyperparameter 
        search. See skforecast.exceptions.warn_skforecast_categories for more
        information.
        Otherwise, the warnings of the candidates are shown once, at the end
        of the search, with the number of candidates in which they are
        raised. The candidates skipped because they raise an error are always
        reported, in a single warning.
    output_file : str, default None
        Specifies the filename or full path where the results should be saved. 
        The results will be saved in a tab-separated values (TSV) format. If 
        `None`, the results will not be saved to a file.

    Returns
    -------
    results : pandas DataFrame
        Results for each combination of parameters.
        A `ValueError` is raised if no candidate can be evaluated, or if the first
        metric is NaN in all of them.

        - column levels: levels configuration for each iteration.
        - column lags: lags configuration for each iteration.
        - column lags_label: descriptive label or alias for the lags.
        - column params: parameters configuration for each iteration.
        - column metric: metric value estimated for each iteration. The resulting 
        metric will be the average of the optimization of all levels.
        - column n_evaluated: number of points that enter the metrics of each
        iteration (true value and prediction not missing), summed over the
        levels. A `MissingValuesWarning` is raised at the end of the search if
        some iterations evaluate less than 95% of the points of the most
        complete one, whose metrics are not comparable.
        - additional n columns with param = value.
    
    """
  
    check_model_selection_forecaster(
        forecaster    = forecaster,
        function_name = 'random_search_forecaster_multiseries'
    )

    param_grid = _sample_param_grid(
                     param_distributions = param_distributions,
                     n_iter              = n_iter,
                     random_state        = random_state,
                     grid_search_name    = 'grid_search_forecaster_multiseries',
                     lags_grid           = lags_grid is not None
                 )

    results = _evaluate_grid_hyperparameters_multiseries(
                  forecaster        = forecaster,
                  series            = series,
                  cv                = cv,
                  param_grid        = param_grid,
                  metric            = metric,
                  aggregate_metric  = aggregate_metric,
                  levels            = levels,
                  exog              = exog,
                  lags_grid         = lags_grid,
                  return_best       = return_best,
                  n_jobs            = n_jobs,
                  verbose           = verbose,
                  show_progress     = show_progress,
                  suppress_warnings = suppress_warnings,
                  output_file       = output_file
              )

    return results


@manage_warnings
def _evaluate_grid_hyperparameters_multiseries(
    forecaster: object,
    series: pd.DataFrame | dict[str, pd.Series | pd.DataFrame],
    cv: TimeSeriesFold | OneStepAheadFold,
    param_grid: dict,
    metric: str | Callable | list[str | Callable],
    aggregate_metric: str | list[str] | None = None,
    levels: str | list[str] | None = None,
    exog: pd.Series | pd.DataFrame | dict[str, pd.Series | pd.DataFrame] | None = None,
    lags_grid: (
        list[int | list[int] | np.ndarray | range | None]
        | dict[str, int | list[int] | np.ndarray | range | None]
        | None
    ) = None,
    return_best: bool = True,
    n_jobs: int | str = 'auto',
    verbose: bool = False,
    show_progress: bool = True,
    suppress_warnings: bool = False,
    output_file: str | None = None
) -> pd.DataFrame:
    """
    Evaluate parameter values for a Forecaster object.
    
    Parameters
    ----------
    forecaster : ForecasterRecursiveMultiSeries, ForecasterDirectMultiVariate, ForecasterRnn
        Forecaster model.
    series : pandas DataFrame, dict
        Training time series.
    cv : TimeSeriesFold, OneStepAheadFold
        TimeSeriesFold or OneStepAheadFold object with the information needed to split
        the data into folds. With a `TimeSeriesFold`, its `window_size` is taken
        from the forecaster; with a `OneStepAheadFold`, only its `initial_train_size`
        is used. The object passed is not modified.
    param_grid : dict
        Dictionary with parameters names (`str`) as keys and lists of parameter
        settings to try as values.
    metric : str, Callable, list
        Metric used to quantify the goodness of fit of the model.
        
        - If `string`: name of the metric, for example `'mean_absolute_error'`
        or `'root_mean_squared_error'`. All accepted names are listed in
        https://skforecast.org/latest/user_guides/metrics.html.
        - If `Callable`: Function with arguments `y_true`, `y_pred` and `y_train`
        (Optional) that returns a float. `y_train` is the series before the
        first forecast origin. `mean_absolute_scaled_error` and
        `root_mean_squared_scaled_error` scale the error of each prediction
        with the one-step naive forecast over the observations before its own
        forecast origin, the same for every forecaster.
        - If `list`: List containing multiple strings and/or Callables.

        The first metric ranks the candidates. Scikit-learn metrics ending in
        `_score` are maximized and those ending in `_error`, `_loss` or
        `_deviance` are minimized. Other functions are minimized in regression
        and maximized in classification, unless their attribute
        `greater_is_better` is set (`True` or `False`).
    aggregate_metric : str, list, default None
        Aggregation method/s used to combine the metric/s of all levels (series)
        when multiple levels are predicted. If list, the first aggregation method
        is used to select the best parameters. If `None`,
        `['weighted_average', 'average', 'pooling']` is used.

        - 'average': the average (arithmetic mean) of all levels.
        - 'weighted_average': the average of the metrics weighted by the number of
        points of each level that enter each metric.
        - 'pooling': the values of all levels are pooled and then the metric is
        calculated.
    levels : str, list, default None
        level (`str`) or levels (`list`) at which the forecaster is optimized. 
        If `None`, all levels are taken into account.
    exog : pandas Series, pandas DataFrame, dict, default None
        Exogenous variables.
    lags_grid : list, dict, default None
        Lists of lags to try, containing int, lists, numpy ndarray, range
        objects or `None`. A `None` element evaluates the forecaster without
        lags, using only its `window_features` (a `ValueError` is raised if
        it has none). If `dict`, the keys are used as labels in the `results`
        DataFrame, and the values are used as the lists of lags to try. If
        `None`, the lags of the forecaster are used.
    return_best : bool, default True
        Refit the `forecaster` using the best found parameters on the whole data.
    n_jobs : int, 'auto', default 'auto'
        The number of jobs to run in parallel, never more than the number of
        folds. If negative, the rule of joblib is used: `cpu_count() + 1 + n_jobs`
        jobs (`-1` uses all the cores, `-2` all but one), at least 1. It cannot be
        `0`. If 'auto', `n_jobs` is set using the function
        skforecast.model_selection._utils.select_n_jobs_backtesting. Ignored for
        `OneStepAheadFold`.
    verbose : bool, default False
        Print number of folds used for cv or backtesting.
    show_progress : bool, default True
        Whether to show a progress bar.
    suppress_warnings: bool, default False
        If `True`, skforecast warnings will be suppressed during the hyperparameter 
        search. See skforecast.exceptions.warn_skforecast_categories for more
        information.
        Otherwise, the warnings of the candidates are shown once, at the end
        of the search, with the number of candidates in which they are
        raised. The candidates skipped because they raise an error are always
        reported, in a single warning.
    output_file : str, default None
        Specifies the filename or full path where the results should be saved. 
        The results will be saved in a tab-separated values (TSV) format. If 
        `None`, the results will not be saved to a file.

    Returns
    -------
    results : pandas DataFrame
        Results for each combination of parameters.
        A `ValueError` is raised if no candidate can be evaluated, or if the first
        metric is NaN in all of them.

        - column levels: levels configuration for each iteration.
        - column lags: lags configuration for each iteration.
        - column lags_label: descriptive label or alias for the lags.
        - column params: parameters configuration for each iteration.
        - n columns with metrics: metric/s value/s estimated for each iteration.
        There is one column for each metric and aggregation method. The name of
        the column follows the pattern `metric__aggregation`.
        - column n_evaluated: number of points that enter the metrics of each
        iteration (true value and prediction not missing), summed over the
        levels. A `MissingValuesWarning` is raised at the end of the search if
        some iterations evaluate less than 95% of the points of the most
        complete one, whose metrics are not comparable.
        - additional n columns with param = value.
    
    """

    forecaster_search = deepcopy_forecaster(forecaster)
    if type(forecaster_search).__name__ == 'ForecasterRecursiveMultiSeries':
        series, series_indexes = check_preprocess_series(series)
        if exog is not None:
            series_names_in_ = list(series.keys())
            exog_dict = {serie: None for serie in series_names_in_}
            exog, _ = check_preprocess_exog_multiseries(
                          series_names_in_  = series_names_in_,
                          series_index_type = type(series_indexes[series_names_in_[0]]),
                          exog              = exog,
                          exog_dict         = exog_dict
                      )
    else:
        # TODO: This only applies to wide DataFrames. Delete when input is always dict
        # in all forecasters.
        if return_best and exog is not None and (len(exog) != len(series)):
            raise ValueError(
                f"`exog` must have same number of samples as `series`. "
                f"length `exog`: ({len(exog)}), length `series`: ({len(series)})"
            )

    cv_name = type(cv).__name__
    if cv_name not in ['TimeSeriesFold', 'OneStepAheadFold']:
        raise TypeError(
            f"`cv` must be an instance of `TimeSeriesFold` or `OneStepAheadFold`. "
            f"Got {type(cv)}."
        )

    # NOTE: An invalid `n_jobs` would make every candidate fail with the same
    # error, so it is checked once here instead of skipping each candidate.
    # With `OneStepAheadFold`, `n_jobs` is ignored.
    if cv_name == 'TimeSeriesFold' and n_jobs != 'auto':
        _resolve_n_jobs(n_jobs)
    
    if cv_name == 'OneStepAheadFold':

        check_one_step_ahead_input(
            forecaster        = forecaster_search,
            cv                = cv,
            metric            = metric,
            series            = series,
            exog              = exog,
            show_progress     = show_progress,
            suppress_warnings = suppress_warnings
        )

        cv = deepcopy(cv)
        initial_train_size = date_to_index_position(
                                 index        = cv._extract_index(series), 
                                 date_input   = cv.initial_train_size, 
                                 method       = 'validation',
                                 date_literal = 'initial_train_size'
                             )
    
    if aggregate_metric is None:
        aggregate_metric = ['weighted_average', 'average', 'pooling']
    if isinstance(aggregate_metric, str):
        aggregate_metric = [aggregate_metric]
    allowed_aggregate_metrics = ['average', 'weighted_average', 'pooling']
    if not set(aggregate_metric).issubset(allowed_aggregate_metrics):
        raise ValueError(
            f"Allowed `aggregate_metric` are: {allowed_aggregate_metrics}. "
            f"Got: {aggregate_metric}."
        )
   
    if not isinstance(metric, list):
        metric = [metric]
    metric = [
        _get_metric(metric=m)
        if isinstance(m, str) else add_y_train_argument(m) 
        for m in metric
    ]
    metric_names = [(m if isinstance(m, str) else m.__name__) for m in metric]
    _check_metric_names_search(metric_names=metric_names)
    
    levels = _initialize_levels_model_selection_multiseries(
                 forecaster = forecaster_search,
                 series     = series,
                 levels     = levels
             )
    
    add_aggregated_metric = True if len(levels) > 1 else False
    # NOTE: Columns of the metrics table of the backtesting, and rows selected
    # from it, in the order of the columns of the results.
    metric_columns = metric_names
    metrics_rows = aggregate_metric if add_aggregated_metric else [levels[0]]
    if add_aggregated_metric:
        metric_names = [
            f"{metric_name}__{aggregation}"
            for metric_name in metric_names
            for aggregation in aggregate_metric
        ]

    lags_grid, lags_label = initialize_lags_grid(forecaster_search, lags_grid)
    if verbose:
        print(
            f"{len(param_grid) * len(lags_grid)} models compared for {len(levels)} "
            f"level(s). Number of iterations: {len(param_grid) * len(lags_grid)}."
        )

    if show_progress:
        lags_grid_tqdm = tqdm(lags_grid.items(), desc='lags grid', position=0)  # ncols=90
    else:
        lags_grid_tqdm = lags_grid.items()
    
    if output_file is not None and os.path.isfile(output_file):
        os.remove(output_file)

    # NOTE: The warnings of the candidates and of the refit are collected and
    # shown once at the end of the search, see `_SearchWarnings`.
    search_warnings = _SearchWarnings(n_candidates=len(param_grid) * len(lags_grid))
    with search_warnings:

        candidate = 0
        lags_list = []
        lags_label_list = []
        params_list = []
        metrics_list = []
        n_evaluated_levels_list = []
        for lags_k, lags_v in lags_grid_tqdm:

            search_warnings.set_candidate(None)
            forecaster_search.set_lags(lags_v)
            lags_v = (
                forecaster_search.lags.copy()
                if forecaster_search.lags is not None
                else None
            )
            if lags_label == 'values':
                lags_k = lags_v

            # NOTE: With a `OneStepAheadFold`, the split is shared by the
            # candidates of the same lags. If it fails, they are skipped.
            split_error = None
            if cv_name == 'OneStepAheadFold':
                try:
                    (
                        X_train,
                        y_train,
                        X_test,
                        y_test,
                        X_train_encoding,
                        X_test_encoding,
                        sample_weight,
                        fit_kwargs
                    ) = _train_test_split_one_step_ahead_search(
                        forecaster         = forecaster_search,
                        cv                 = cv,
                        initial_train_size = initial_train_size,
                        series             = series,
                        exog               = exog,
                        levels             = levels
                    )
                    estimator_cat_params = _get_estimator_categorical_set_params(
                        forecaster_search
                    )
                except Exception as e:
                    split_error = e

            if show_progress:
                param_grid_tqdm = tqdm(param_grid, desc='params grid', position=1, leave=False)
            else:
                param_grid_tqdm = param_grid
        
            for params in param_grid_tqdm:

                candidate += 1
                search_warnings.set_candidate(candidate)
                if split_error is not None:
                    search_warnings.add_skipped(
                        lags=lags_k, params=params, error=split_error
                    )
                    continue
                try:
                    forecaster_search.set_params(params)
                    if (
                        cv_name == 'OneStepAheadFold'
                        and forecaster_search.categorical_features is not None
                    ):
                        # NOTE: Same restore of the categorical configuration
                        # as in grid search.
                        _restore_estimator_categorical_set_params(
                            forecaster_search, estimator_cat_params
                        )
            
                    if cv_name == 'TimeSeriesFold':

                        # NOTE: Same resolution of `n_jobs='auto'` as in grid search.
                        n_jobs_candidate = (
                            select_n_jobs_backtesting(
                                forecaster=forecaster_search, refit=cv.refit
                            )
                            if n_jobs == 'auto'
                            else n_jobs
                        )
                        metrics, _ = backtesting_forecaster_multiseries(
                            forecaster            = forecaster_search,
                            series                = series,
                            cv                    = cv,
                            exog                  = exog,
                            levels                = levels,
                            metric                = metric,
                            add_aggregated_metric = add_aggregated_metric,
                            interval              = None,
                            verbose               = verbose,
                            n_jobs                = n_jobs_candidate,
                            show_progress         = False,
                            suppress_warnings     = suppress_warnings
                        )

                    else:

                        metrics, _ = _predict_and_calculate_metrics_one_step_ahead_multiseries(
                            forecaster            = forecaster_search,
                            series                = series,
                            X_train               = X_train,
                            y_train               = y_train,
                            X_test                = X_test,
                            y_test                = y_test,
                            X_train_encoding      = X_train_encoding,
                            X_test_encoding       = X_test_encoding,
                            levels                = levels,
                            metrics               = metric,
                            add_aggregated_metric = add_aggregated_metric,
                            sample_weight         = sample_weight,
                            fit_kwargs            = fit_kwargs,
                            return_predictions    = False
                        )
            
                except Exception as e:
                    search_warnings.add_skipped(lags=lags_k, params=params, error=e)
                    continue

                n_evaluated, n_evaluated_levels = _get_n_evaluated_search_multiseries(
                                                      metrics = metrics,
                                                      row     = metrics_rows[0],
                                                      levels  = levels
                                                  )
                metrics = pd.DataFrame(
                              data    = [_select_metrics_search_multiseries(
                                             metrics      = metrics,
                                             metric_names = metric_columns,
                                             rows         = metrics_rows
                                         )],
                              columns = metric_names
                          )
                metrics[N_EVALUATED_NAME] = n_evaluated

                lags_list.append(lags_v)
                lags_label_list.append(lags_k)
                params_list.append(params)
                metrics_list.append(metrics)
                n_evaluated_levels_list.append(n_evaluated_levels)

                if output_file is not None:
                    header = [
                        'levels', 'lags', 'lags_label', 'params', *metric_names,
                        N_EVALUATED_NAME, *params.keys()
                    ]
                    row = [
                        levels,
                        lags_v,
                        lags_k,
                        params,
                        *metrics.loc[0, metric_names].to_list(),
                        n_evaluated,
                        *params.values()
                    ]
                    if not os.path.isfile(output_file):
                        with open(output_file, 'w', newline='') as f:
                            f.write('\t'.join(header) + '\n')
                            f.write('\t'.join([str(r) for r in row]) + '\n')
                    else:
                        with open(output_file, 'a', newline='') as f:
                            f.write('\t'.join([str(r) for r in row]) + '\n')

    _check_search_has_results(
        metric_values   = [m.loc[0, metric_names[0]] for m in metrics_list],
        metric_name     = metric_names[0],
        search_warnings = search_warnings,
        n_params        = len(param_grid)
    )

    direction = _get_search_direction(
                    metric=metric[0], forecaster=forecaster_search
                )
    results = pd.concat(metrics_list, axis=0, ignore_index=True)
    results.insert(0, 'levels', [levels] * len(results))
    results.insert(1, 'lags', lags_list)
    results.insert(2, 'lags_label', lags_label_list)
    results.insert(3, 'params', params_list)
    results = results.sort_values(
                  by=metric_names[0], ascending=direction == 'minimize'
              )
    # NOTE: Points evaluated of each level, in the order of the ranking.
    n_evaluated_levels = np.vstack(n_evaluated_levels_list)[results.index]
    results = results.reset_index(drop=True)
    results = pd.concat([results, results['params'].apply(pd.Series)], axis=1)

    if return_best:

        best_lags = results.loc[0, 'lags']
        best_params = results.loc[0, 'params']
        best_metric = results.loc[0, metric_names[0]]

        # NOTE: Here we use the actual forecaster passed by the user
        forecaster.set_lags(best_lags)
        forecaster.set_params(best_params)

        search_warnings.set_candidate(None)
        with search_warnings:
            series_refit, exog_refit = _drop_series_too_short_refit(
                                           forecaster = forecaster,
                                           series     = series,
                                           exog       = exog
                                       )
            forecaster.fit(
                series                    = series_refit, 
                exog                      = exog_refit, 
                store_in_sample_residuals = True, 
                suppress_warnings         = suppress_warnings
            )

        if len(levels) > 20:
            levels_print = levels[:10] + ["..."] + levels[-10:]
        else:
            levels_print = levels

        if verbose:
            print(
                f"`Forecaster` refitted using the best-found lags and parameters, "
                f"and the whole data set: \n"
                f"  Lags: {best_lags} \n"
                f"  Parameters: {best_params}\n"
                f"  {'Backtesting' if cv_name == 'TimeSeriesFold' else 'One-step-ahead'} "
                f"metric: {best_metric}\n"
                f"  Levels: {levels_print}"
            )

    if _n_evaluated_covers_levels_not_predicted(
        n_evaluated        = results[N_EVALUATED_NAME].to_numpy(),
        n_evaluated_levels = n_evaluated_levels
    ):
        search_warnings.discard(MissingValuesWarning, LEVELS_NOT_PREDICTED_WARNING)
    search_warnings.emit(n_params=len(param_grid))

    _warn_n_evaluated_search(
        n_evaluated        = results[N_EVALUATED_NAME].to_numpy(),
        n_evaluated_levels = n_evaluated_levels,
        lags               = results['lags_label'].tolist(),
        candidate_ids      = results.index.tolist(),
        levels             = levels
    )

    return results


@manage_warnings
def bayesian_search_forecaster_multiseries(
    forecaster: object,
    series: pd.DataFrame | dict[str, pd.Series | pd.DataFrame],
    cv: TimeSeriesFold | OneStepAheadFold,
    search_space: Callable,
    metric: str | Callable | list[str | Callable],
    aggregate_metric: str | list[str] | None = None,
    levels: str | list[str] | None = None,
    exog: pd.Series | pd.DataFrame | dict[str, pd.Series | pd.DataFrame] | None = None,
    n_trials: int = 20,
    random_state: int = 123,
    return_best: bool = True,
    n_jobs: int | str = 'auto',
    verbose: bool = False,
    show_progress: bool = True,
    suppress_warnings: bool = False,
    output_file: str | None = None,
    kwargs_create_study: dict | None = None,
    kwargs_study_optimize: dict | None = None
) -> tuple[pd.DataFrame, object]:
    """
    Bayesian search for hyperparameters of a Forecaster object using optuna library.
    
    Parameters
    ----------
    forecaster : ForecasterRecursiveMultiSeries, ForecasterDirectMultiVariate, ForecasterRnn
        Forecaster model.
    series : pandas DataFrame, dict
        Training time series.
    cv : TimeSeriesFold, OneStepAheadFold
        TimeSeriesFold or OneStepAheadFold object with the information needed to split
        the data into folds. With a `TimeSeriesFold`, its `window_size` is taken
        from the forecaster; with a `OneStepAheadFold`, only its `initial_train_size`
        is used. The object passed is not modified.
    search_space : Callable
        Function with argument `trial` which returns a dictionary with parameters names 
        (`str`) as keys and Trial object from optuna (trial.suggest_float, 
        trial.suggest_int, trial.suggest_categorical) as values.
    metric : str, Callable, list
        Metric used to quantify the goodness of fit of the model.
        
        - If `string`: name of the metric, for example `'mean_absolute_error'`
        or `'root_mean_squared_error'`. All accepted names are listed in
        https://skforecast.org/latest/user_guides/metrics.html.
        - If `Callable`: Function with arguments `y_true`, `y_pred` and `y_train`
        (Optional) that returns a float. `y_train` is the series before the
        first forecast origin. `mean_absolute_scaled_error` and
        `root_mean_squared_scaled_error` scale the error of each prediction
        with the one-step naive forecast over the observations before its own
        forecast origin, the same for every forecaster.
        - If `list`: List containing multiple strings and/or Callables.

        The first metric ranks the candidates. Scikit-learn metrics ending in
        `_score` are maximized and those ending in `_error`, `_loss` or
        `_deviance` are minimized. Other functions are minimized in regression
        and maximized in classification, unless their attribute
        `greater_is_better` is set (`True` or `False`).
    aggregate_metric : str, list, default None
        Aggregation method/s used to combine the metric/s of all levels (series)
        when multiple levels are predicted. If list, the first aggregation method
        is used to select the best parameters. If `None`,
        `['weighted_average', 'average', 'pooling']` is used.

        - 'average': the average (arithmetic mean) of all levels.
        - 'weighted_average': the average of the metrics weighted by the number of
        points of each level that enter each metric.
        - 'pooling': the values of all levels are pooled and then the metric is
        calculated.
    levels : str, list, default None
        level (`str`) or levels (`list`) at which the forecaster is optimized. 
        If `None`, all levels are taken into account.
    exog : pandas Series, pandas DataFrame, dict, default None
        Exogenous variables.
    n_trials : int, default 20
        Number of parameter settings (configurations) sampled during the search.
        With the default `TPESampler`, the first `n_startup_trials` (10 by
        default) are drawn by random sampling to seed the search, and the TPE
        algorithm only guides sampling from the 11th trial onward. For meaningful
        Bayesian optimization, `n_trials` should therefore be clearly larger than
        10 (for example 30 to 50 or more). This threshold changes if a custom
        sampler with a different `n_startup_trials` is passed in
        `kwargs_create_study`. Larger values increase run time, since each trial
        triggers a full evaluation.
    random_state : int, default 123
        Seed for the `TPESampler` for reproducible output. When a custom sampler
        is passed in `kwargs_create_study`, the seed must be set within that
        sampler. For example `{'sampler': TPESampler(seed=145)}`.
    return_best : bool, default True
        Refit the `forecaster` using the best found parameters on the whole data.
    n_jobs : int, 'auto', default 'auto'
        The number of jobs to run in parallel, never more than the number of
        folds. If negative, the rule of joblib is used: `cpu_count() + 1 + n_jobs`
        jobs (`-1` uses all the cores, `-2` all but one), at least 1. It cannot be
        `0`. If 'auto', `n_jobs` is set using the function
        skforecast.model_selection._utils.select_n_jobs_backtesting. Ignored for
        `OneStepAheadFold`.
    verbose : bool, default False
        Print number of folds used for cv or backtesting.
    show_progress : bool, default True
        Whether to show a progress bar.
    suppress_warnings: bool, default False
        If `True`, skforecast warnings will be suppressed during the hyperparameter
        search. See skforecast.exceptions.warn_skforecast_categories for more
        information.
        Otherwise, the warnings of the trials are shown once, at the end of
        the search, with the number of trials in which they are raised. The
        trials skipped because they raise an error, or because the first metric
        is NaN, are always reported, in a single warning.
    output_file : str, default None
        Specifies the filename or full path where the optuna logging output
        should be saved. If `None`, logging output will not be redirected to
        a file.
    kwargs_create_study : dict, default None
        Additional keyword arguments (key, value mappings) to pass to optuna.create_study().
        If default, the direction is inferred from the first metric (see
        `metric`), and a `TPESampler(multivariate=True, group=True, seed=random_state)`
        sampler is used during optimization. If `direction` is passed, the order
        of `results` and the parameters selected with `return_best` follow it
        (a warning is raised if it contradicts the direction of the metric).
    kwargs_study_optimize : dict, default None
        Additional keyword arguments (key, value mappings) to pass to study.optimize().
        The trials whose evaluation raises an error, or whose first metric is
        NaN, are marked as failed and skipped, also when `catch` is passed (its
        errors are kept). An error in `search_space` stops the search. `n_jobs`
        is ignored with an `IgnoredArgumentWarning`: the trials are evaluated
        one at a time.

    Returns
    -------
    results : pandas DataFrame
        Results for each combination of parameters.
        A `ValueError` is raised if no trial can be evaluated, or if the first
        metric is NaN in all of them (to inspect the study in that case, pass a
        `storage` in `kwargs_create_study`).

        - column trial_number: optuna trial number for each iteration. Use
          `study.trials[trial_number]` to access the full optuna trial object.
        - column levels: levels configuration for each iteration.
        - column lags: lags configuration for each iteration.
        - column params: parameters configuration for each iteration.
        - column metric: metric value estimated for each iteration. The resulting 
        metric will be the average of the optimization of all levels.
        - column n_evaluated: number of points that enter the metrics of each
        iteration (true value and prediction not missing), summed over the
        levels. A `MissingValuesWarning` is raised at the end of the search if
        some iterations evaluate less than 95% of the points of the most
        complete one, whose metrics are not comparable.
        - additional n columns with param = value.
    study : optuna Study
        The optuna study object containing all optimization trials. Access the
        best trial via `study.best_trial`.
    
    """

    check_model_selection_forecaster(
        forecaster    = forecaster,
        function_name = 'bayesian_search_forecaster_multiseries'
    )

    cv_name = type(cv).__name__
    if cv_name not in ['TimeSeriesFold', 'OneStepAheadFold']:
        raise TypeError(
            f"`cv` must be an instance of `TimeSeriesFold` or `OneStepAheadFold`. "
            f"Got {type(cv)}."
        )

    # NOTE: An invalid `n_jobs` would make every candidate fail with the same
    # error, so it is checked once here instead of skipping each candidate.
    # With `OneStepAheadFold`, `n_jobs` is ignored.
    if cv_name == 'TimeSeriesFold' and n_jobs != 'auto':
        _resolve_n_jobs(n_jobs)

    forecaster_search = deepcopy_forecaster(forecaster)
    forecaster_name = forecaster_search.__skforecast_tags__['forecaster_name']

    if forecaster_name == 'ForecasterRecursiveMultiSeries':
        series, series_indexes = check_preprocess_series(series)
        if exog is not None:
            series_names_in_ = list(series.keys())
            exog_dict = {serie: None for serie in series_names_in_}
            exog, _ = check_preprocess_exog_multiseries(
                          series_names_in_  = series_names_in_,
                          series_index_type = type(series_indexes[series_names_in_[0]]),
                          exog              = exog,
                          exog_dict         = exog_dict
                      )
    else:
        # TODO: This only applies to wide DataFrames. Delete when input is always dict
        # in all forecasters.
        if return_best and exog is not None and (len(exog) != len(series)):
            raise ValueError(
                f"`exog` must have same number of samples as `series`. "
                f"length `exog`: ({len(exog)}), length `series`: ({len(series)})"
            )
    
    if cv_name == 'OneStepAheadFold':

        check_one_step_ahead_input(
            forecaster        = forecaster_search,
            cv                = cv,
            metric            = metric,
            series            = series,
            exog              = exog,
            show_progress     = show_progress,
            suppress_warnings = suppress_warnings
        )

        initial_train_size = date_to_index_position(
                                 index        = cv._extract_index(series), 
                                 date_input   = cv.initial_train_size, 
                                 method       = 'validation',
                                 date_literal = 'initial_train_size'
                             )
    
    if aggregate_metric is None:
        aggregate_metric = ['weighted_average', 'average', 'pooling']
    if isinstance(aggregate_metric, str):
        aggregate_metric = [aggregate_metric]
    allowed_aggregate_metrics = ['average', 'weighted_average', 'pooling']
    if not set(aggregate_metric).issubset(allowed_aggregate_metrics):
        raise ValueError(
            f"Allowed `aggregate_metric` are: {allowed_aggregate_metrics}. "
            f"Got: {aggregate_metric}."
        )

    if not isinstance(metric, list):
        metric = [metric]
    metric = [
        _get_metric(metric=m)
        if isinstance(m, str)
        else add_y_train_argument(m) 
        for m in metric
    ]
    metric_names = [(m if isinstance(m, str) else m.__name__) for m in metric]
    _check_metric_names_search(metric_names=metric_names)
    
    levels = _initialize_levels_model_selection_multiseries(
                 forecaster = forecaster_search,
                 series     = series,
                 levels     = levels
             )
    add_aggregated_metric = True if len(levels) > 1 else False
    # NOTE: Columns of the metrics table of the backtesting, and rows selected
    # from it, in the order of the columns of the results.
    metric_columns = metric_names
    metrics_rows = aggregate_metric if add_aggregated_metric else [levels[0]]
    if add_aggregated_metric:
        metric_names = [
            f"{metric_name}__{aggregation}"
            for metric_name in metric_names
            for aggregation in aggregate_metric
        ]

    # NOTE: Points evaluated of each level of each trial, for the warning about
    # the points evaluated at the end of the search.
    n_evaluated_levels_trials = {}

    # Objective function using backtesting_forecaster_multiseries
    if cv_name == 'TimeSeriesFold':
        
        def _objective(
            trial,
            search_space          = search_space,
            forecaster_search     = forecaster_search,
            series                = series,
            cv                    = cv,
            exog                  = exog,
            levels                = levels,
            metric                = metric,
            add_aggregated_metric = add_aggregated_metric,
            aggregate_metric      = aggregate_metric,
            metric_names          = metric_names,
            n_jobs                = n_jobs,
            verbose               = verbose,
            suppress_warnings     = suppress_warnings
        ) -> float:
            
            search_warnings.set_candidate(trial.number)
            sample = search_space(trial)
            if sample.keys() != trial.params.keys():
                raise ValueError(
                    f"`search_space` dict keys must match the names passed to "
                    f"`trial.suggest_*()`.\n"
                    f"  Dict keys    : {list(sample.keys())}\n"
                    f"  Suggest names: {list(trial.params.keys())}"
                )
            sample_params = {k: v for k, v in sample.items() if k != 'lags'}
            forecaster_search.set_params(sample_params)
            if "lags" in sample:
                forecaster_search.set_lags(sample['lags'])

            # NOTE: Same resolution of `n_jobs='auto'` as in grid search.
            n_jobs_candidate = (
                select_n_jobs_backtesting(
                    forecaster=forecaster_search, refit=cv.refit
                )
                if n_jobs == 'auto'
                else n_jobs
            )
            try:
                metrics, _ = backtesting_forecaster_multiseries(
                                 forecaster            = forecaster_search,
                                 series                = series,
                                 cv                    = cv,
                                 exog                  = exog,
                                 levels                = levels,
                                 metric                = metric,
                                 add_aggregated_metric = add_aggregated_metric,
                                 n_jobs                = n_jobs_candidate,
                                 verbose               = verbose,
                                 show_progress         = False,
                                 suppress_warnings     = suppress_warnings
                             )
            except Exception as e:
                raise _skip_trial(search_warnings, trial, error=e) from e

            n_evaluated, n_evaluated_levels = _get_n_evaluated_search_multiseries(
                                                  metrics = metrics,
                                                  row     = metrics_rows[0],
                                                  levels  = levels
                                              )
            n_evaluated_levels_trials[trial.number] = n_evaluated_levels
            metrics = pd.DataFrame(
                          data    = [_select_metrics_search_multiseries(
                                         metrics      = metrics,
                                         metric_names = metric_columns,
                                         rows         = metrics_rows
                                     )],
                          columns = metric_names
                      )
            
            # Store all metrics in the trial using optuna's user_attrs mechanism.
            # The number of points evaluated is stored, but not optimized.
            for m_name in metric_names:
                trial.set_user_attr(m_name, float(metrics.loc[0, m_name]))
            trial.set_user_attr(N_EVALUATED_NAME, n_evaluated)
            _check_trial_metric(
                search_warnings, trial, metric_names[0], metrics.loc[0, metric_names[0]]
            )

            return metrics.loc[0, metric_names[0]]
    
    else:

        _SENTINEL = object()
        _MAX_CACHE_SIZE = 10
        _cached_split = {}

        def _objective(
            trial,
            search_space          = search_space,
            forecaster_search     = forecaster_search,
            series                = series,
            cv                    = cv,
            exog                  = exog,
            levels                = levels,
            metric                = metric,
            add_aggregated_metric = add_aggregated_metric,
            aggregate_metric      = aggregate_metric,
            metric_names          = metric_names
        ) -> float:
            
            search_warnings.set_candidate(trial.number)
            sample = search_space(trial)
            if sample.keys() != trial.params.keys():
                raise ValueError(
                    f"`search_space` dict keys must match the names passed to "
                    f"`trial.suggest_*()`.\n"
                    f"  Dict keys    : {list(sample.keys())}\n"
                    f"  Suggest names: {list(trial.params.keys())}"
                )
            sample_params = {k: v for k, v in sample.items() if k != 'lags'}
            forecaster_search.set_params(sample_params)

            current_lags = sample.get('lags', _SENTINEL)
            if current_lags is not _SENTINEL:
                forecaster_search.set_lags(current_lags)

            # NOTE: The split is cached by lags, also its error. Its warnings
            # are raised outside the trials, so they are shown as they are.
            lags_key = _make_lags_hashable(current_lags, sentinel=_SENTINEL)
            if lags_key not in _cached_split:

                if len(_cached_split) >= _MAX_CACHE_SIZE:
                    _cached_split.pop(next(iter(_cached_split)))

                search_warnings.set_candidate(None)
                try:
                    _cached_split[lags_key] = (
                        *_train_test_split_one_step_ahead_search(
                            forecaster         = forecaster_search,
                            cv                 = cv,
                            initial_train_size = initial_train_size,
                            series             = series,
                            exog               = exog,
                            levels             = levels
                        ),
                        _get_estimator_categorical_set_params(forecaster_search)
                    )
                except Exception as e:
                    _cached_split[lags_key] = e
                finally:
                    search_warnings.set_candidate(trial.number)

            split = _cached_split[lags_key]
            if isinstance(split, Exception):
                raise _skip_trial(search_warnings, trial, error=split) from split
            (
                X_train, y_train, X_test, y_test,
                X_train_encoding, X_test_encoding,
                sample_weight, fit_kwargs,
                _estimator_cat_params
            ) = split
            _restore_estimator_categorical_set_params(
                forecaster_search, _estimator_cat_params
            )

            try:
                metrics, _ = _predict_and_calculate_metrics_one_step_ahead_multiseries(
                                 forecaster            = forecaster_search,
                                 series                = series,
                                 X_train               = X_train,
                                 y_train               = y_train,
                                 X_test                = X_test,
                                 y_test                = y_test,
                                 X_train_encoding      = X_train_encoding,
                                 X_test_encoding       = X_test_encoding,
                                 levels                = levels,
                                 metrics               = metric,
                                 add_aggregated_metric = add_aggregated_metric,
                                 sample_weight         = sample_weight,
                                 fit_kwargs            = fit_kwargs,
                                 return_predictions    = False
                             )
            except Exception as e:
                raise _skip_trial(search_warnings, trial, error=e) from e

            n_evaluated, n_evaluated_levels = _get_n_evaluated_search_multiseries(
                                                  metrics = metrics,
                                                  row     = metrics_rows[0],
                                                  levels  = levels
                                              )
            n_evaluated_levels_trials[trial.number] = n_evaluated_levels
            metrics = pd.DataFrame(
                          data    = [_select_metrics_search_multiseries(
                                         metrics      = metrics,
                                         metric_names = metric_columns,
                                         rows         = metrics_rows
                                     )],
                          columns = metric_names
                      )
            
            # Store all metrics in the trial using optuna's user_attrs mechanism.
            # The number of points evaluated is stored, but not optimized.
            for m_name in metric_names:
                trial.set_user_attr(m_name, float(metrics.loc[0, m_name]))
            trial.set_user_attr(N_EVALUATED_NAME, n_evaluated)
            _check_trial_metric(
                search_warnings, trial, metric_names[0], metrics.loc[0, metric_names[0]]
            )

            return metrics.loc[0, metric_names[0]]
    
    kwargs_create_study = kwargs_create_study.copy() if kwargs_create_study is not None else {}
    if 'direction' not in kwargs_create_study:
        kwargs_create_study['direction'] = _get_search_direction(
            metric=metric[0], forecaster=forecaster_search
        )
    if 'sampler' not in kwargs_create_study:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                'ignore',
                message='.*multivariate.*|.*group.*'
            )
            kwargs_create_study['sampler'] = TPESampler(
                multivariate=True, group=True, seed=random_state
            )
    
    kwargs_study_optimize = kwargs_study_optimize.copy() if kwargs_study_optimize is not None else {}
    _warn_n_jobs_study_optimize(kwargs_study_optimize)
    if show_progress:
        kwargs_study_optimize['show_progress_bar'] = True
    else:
        kwargs_study_optimize.setdefault('show_progress_bar', False)
    
    if output_file is not None:
        # Redirect optuna logging to file
        optuna.logging.disable_default_handler()
        logger = logging.getLogger('optuna')
        logger.setLevel(logging.INFO)
        for handler in logger.handlers.copy():
            if isinstance(handler, logging.StreamHandler):
                logger.removeHandler(handler)
        handler = logging.FileHandler(output_file, mode="w")
        logger.addHandler(handler)
    else:
        logging.getLogger("optuna").setLevel(logging.WARNING)
        optuna.logging.disable_default_handler()

    study = optuna.create_study(**kwargs_create_study)
    direction = _check_study_direction(study=study, metric=metric[0])

    # NOTE: The warnings of the trials and of the refit are collected and
    # shown once at the end of the search, see `_SearchWarnings`. A study
    # loaded from storage can have trials of previous calls.
    search_warnings = _SearchWarnings(n_candidates=n_trials, candidate_name='trial')
    n_trials_previous = len(study.trials)
    try:
        with search_warnings:
            _optimize_study(
                study                 = study,
                objective             = _objective,
                n_trials              = n_trials,
                kwargs_study_optimize = kwargs_study_optimize,
                filter_logs           = output_file is None
            )
    finally:
        if output_file is not None:
            handler.close()
            logger.removeHandler(handler)

    _check_study_has_results(
        study             = study,
        metric_name       = metric_names[0],
        search_warnings   = search_warnings,
        n_trials_previous = n_trials_previous
    )

    lags_list = []
    params_list = []
    metrics_data = []
    trial_number_list = []
    for trial in study.get_trials(states=[TrialState.COMPLETE]):
        estimator_params = {k: v for k, v in trial.params.items() if k != 'lags'}
        lags = trial.params.get(
            'lags',
            forecaster_search.lags if hasattr(forecaster_search, 'lags') else None
        )
        params_list.append(estimator_params)
        lags_list.append(lags)
        trial_number_list.append(trial.number)
        metrics_data.append(
            {
                **{m_name: trial.user_attrs[m_name] for m_name in metric_names},
                # NOTE: A study loaded from storage can have trials of a
                # previous version without `n_evaluated`.
                N_EVALUATED_NAME: trial.user_attrs.get(N_EVALUATED_NAME, np.nan)
            }
        )
    
    if forecaster_name not in ['ForecasterDirectMultiVariate']:
        lags_list = [
            initialize_lags(forecaster_name=forecaster_name, lags=lag)[0]
            for lag in lags_list
        ]
    else:
        lags_list_initialized = []
        for lags in lags_list:
            if isinstance(lags, dict):
                for key in lags:
                    if lags[key] is None:
                        lags[key] = None
                    else:
                        lags[key] = initialize_lags(
                                        forecaster_name = forecaster_name,
                                        lags            = lags[key]
                                    )[0]
            else:
                lags = initialize_lags(
                           forecaster_name = forecaster_name,
                           lags            = lags
                       )[0]
            lags_list_initialized.append(lags)
        
        lags_list = lags_list_initialized

    results = pd.DataFrame(metrics_data, columns=[*metric_names, N_EVALUATED_NAME])
    results.insert(0, 'trial_number', trial_number_list)
    results.insert(1, 'levels', [levels] * len(results))
    results.insert(2, 'lags', lags_list)
    results.insert(3, 'params', params_list)
    results = (
        results
        .sort_values(by=metric_names[0], ascending=direction == 'minimize')
        .reset_index(drop=True)
    )
    results = pd.concat([results, results['params'].apply(pd.Series)], axis=1)
    
    if return_best:
        
        best_lags = results.loc[0, 'lags']
        best_params = results.loc[0, 'params']
        best_metric = results.loc[0, metric_names[0]]
        
        # NOTE: Here we use the actual forecaster passed by the user
        forecaster.set_lags(best_lags)
        forecaster.set_params(best_params)

        search_warnings.set_candidate(None)
        with search_warnings:
            series_refit, exog_refit = _drop_series_too_short_refit(
                                           forecaster = forecaster,
                                           series     = series,
                                           exog       = exog
                                       )
            forecaster.fit(
                series                    = series_refit, 
                exog                      = exog_refit, 
                store_in_sample_residuals = True, 
                suppress_warnings         = suppress_warnings
            )

        if len(levels) > 20:
            levels_print = levels[:10] + ["..."] + levels[-10:]
        else:
            levels_print = levels
        
        if verbose:
            print(
                f"`Forecaster` refitted using the best-found lags and parameters, "
                f"and the whole data set: \n"
                f"  Lags: {best_lags} \n"
                f"  Parameters: {best_params}\n"
                f"  {'Backtesting' if cv_name == 'TimeSeriesFold' else 'One-step-ahead'} "
                f"metric: {best_metric}\n"
                f"  Levels: {levels_print}"
            )

    # NOTE: Only the trials run in this call have the points evaluated of each
    # level, a study loaded from storage (`load_if_exists`) can have others.
    results_trials = results.loc[
        results['trial_number'].isin(n_evaluated_levels_trials)
    ]
    n_evaluated_levels = [
        n_evaluated_levels_trials[trial_number]
        for trial_number in results_trials['trial_number']
    ]
    if _n_evaluated_covers_levels_not_predicted(
        n_evaluated        = results_trials[N_EVALUATED_NAME].to_numpy(),
        n_evaluated_levels = n_evaluated_levels
    ):
        search_warnings.discard(MissingValuesWarning, LEVELS_NOT_PREDICTED_WARNING)
    search_warnings.emit(n_candidates=len(study.trials) - n_trials_previous)

    _warn_n_evaluated_search(
        n_evaluated        = results_trials[N_EVALUATED_NAME].to_numpy(),
        n_evaluated_levels = n_evaluated_levels,
        lags               = results_trials['lags'].tolist(),
        candidate_ids      = results_trials['trial_number'].tolist(),
        levels             = levels,
        candidate_name     = 'trial',
        best_is_first      = len(results_trials) > 0 and results_trials.index[0] == 0
    )

    return results, study


@manage_warnings
def bayesian_search_foundation(
    forecaster: object,
    series: pd.Series | pd.DataFrame | dict[str, pd.Series | pd.DataFrame],
    cv: TimeSeriesFold,
    search_space: Callable,
    metric: str | Callable | list[str | Callable],
    aggregate_metric: str | list[str] | None = None,
    levels: str | list[str] | None = None,
    exog: pd.Series | pd.DataFrame | dict | None = None,
    n_trials: int = 20,
    random_state: int = 123,
    return_best: bool = True,
    verbose: bool = False,
    show_progress: bool = True,
    suppress_warnings: bool = False,
    output_file: str | None = None,
    kwargs_create_study: dict | None = None,
    kwargs_study_optimize: dict | None = None,
) -> tuple[pd.DataFrame, object]:
    """
    Bayesian search for inference-time configuration of a ForecasterFoundation
    object using the optuna library.

    Foundation models are zero-shot (no weight training), so only inference-time
    parameters are tuned. The most impactful parameter is `context_length`, which
    controls how many past observations are fed to the model; shorter contexts
    reduce memory and latency while potentially sacrificing accuracy. Additional
    adapter-specific parameters may be tuned (see `search_space`).

    For each trial, the sampled configuration is evaluated with
    `backtesting_foundation` (`TimeSeriesFold`). Returns a ranked results 
    DataFrame and the optuna `Study` object.

    Only `TimeSeriesFold` is supported; `OneStepAheadFold` is incompatible
    with zero-shot foundation semantics.

    Parameters
    ----------
    forecaster : ForecasterFoundation
        Forecaster model. Must be a `ForecasterFoundation` instance.
    series : pandas Series, pandas DataFrame, dict
        Training time series. Passed directly to `backtesting_foundation`.
    cv : TimeSeriesFold
        TimeSeriesFold object with the information needed to split the data into
        folds. Its `window_size` is taken from the forecaster (the context
        length), and the object passed is not modified. `refit` and
        `fixed_train_size` are ignored: the context grows with each fold.
        `OneStepAheadFold` is not accepted and raises `TypeError`.
    search_space : Callable
        Function with argument `trial` which returns a dictionary with parameter
        names (`str`) as keys and Trial object from optuna
        (`trial.suggest_float`, `trial.suggest_int`,
        `trial.suggest_categorical`) as values. All keys must match the names
        passed to the suggest calls (`trial.params` keys).

        Tunable parameters per model:

        - All models: `context_length` (int or categorical list).
        - Amazon Chronos-2 and Chronos-3: `cross_learning` (bool).
        - Soda-INRIA TabICL, Prior Labs TabPFN-TS: `point_estimate` (str),
        `temporal_features` (list).
        - Synthefy Nori: `point_estimate` (str), `add_calendar_features`
        (bool), `n_fourier_terms` (int).

        `past_only_exog` cannot be included in the search space: it is
        taken from the forecaster and applies to every trial.

        Note: changing `model_id`, device arguments, or `torch_dtype` forces a
        full model reload and is expensive. Changing `context_length` also
        forces a reload on TabICL and TabPFN-TS (on TimesFM 2.5 it only
        recompiles the loaded model, on Moirai 2.0 it only rebuilds the inference
        wrapper, and TimesFM 3.0 is unaffected, since `context_length` does not
        affect its loaded model).
    metric : str, Callable, list
        Metric used to quantify the goodness of fit of the model.

        - If `str`: name of the metric, for example `'mean_absolute_error'` or
          `'root_mean_squared_error'`. All accepted names are listed in
          https://skforecast.org/latest/user_guides/metrics.html.
        - If `Callable`: Function with arguments `y_true`, `y_pred` and
          `y_train` (optional) that returns a float. `y_train` is the series
          before the first forecast origin. `mean_absolute_scaled_error` and
          `root_mean_squared_scaled_error` scale the error of each prediction
          with the one-step naive forecast over the observations before its
          own forecast origin, the same for every forecaster.
        - If `list`: List containing multiple strings and/or callables.

        The first metric ranks the candidates. Scikit-learn metrics ending in
        `_score` are maximized and those ending in `_error`, `_loss` or
        `_deviance` are minimized. Other functions are minimized in regression
        and maximized in classification, unless their attribute
        `greater_is_better` is set (`True` or `False`).
    aggregate_metric : str, list, default None
        Aggregation method(s) used to combine the metric(s) of all levels (series)
        when multiple levels are predicted. If list, the first aggregation method
        is used to select the best parameters. If `None`,
        `['weighted_average', 'average', 'pooling']` is used.

        - 'average': the arithmetic mean of all levels.
        - 'weighted_average': the mean weighted by the number of points of each
        level that enter each metric.
        - 'pooling': values of all levels are pooled and then the metric is
        calculated.
    levels : str, list, default None
        Level(s) at which the forecaster is optimized. If `None`, all levels
        present in `series` are used.
    exog : pandas Series, pandas DataFrame, dict, default None
        Exogenous variables. The columns declared in `past_only_exog` of
        the forecaster are used only as historical values in every fold. A
        declared name that is not a column of the exog of any series raises
        a `ValueError` before the search starts.
    n_trials : int, default 20
        Number of parameter settings (configurations) sampled during the search.
        With the default `TPESampler`, the first `n_startup_trials` (10 by
        default) are drawn by random sampling to seed the search, and the TPE
        algorithm only guides sampling from the 11th trial onward. For meaningful
        Bayesian optimization, `n_trials` should therefore be clearly larger than
        10 (for example 30 to 50 or more). This threshold changes if a custom
        sampler with a different `n_startup_trials` is passed in
        `kwargs_create_study`. Larger values increase run time, since each trial
        triggers a full evaluation.
    random_state : int, default 123
        Seed for the `TPESampler` for reproducible output. When a custom sampler
        is passed in `kwargs_create_study`, the seed must be set within that
        sampler. For example `{'sampler': TPESampler(seed=145)}`.
    return_best : bool, default True
        Refit the original `forecaster` using the best-found parameters on the
        whole data set after the search.
    verbose : bool, default False
        Print number of folds used for cross-validation.
    show_progress : bool, default True
        Whether to show a progress bar.
    suppress_warnings : bool, default False
        If `True`, skforecast warnings will be suppressed during the search.
        See `skforecast.exceptions.warn_skforecast_categories` for details.
        Otherwise, the warnings of the trials are shown once, at the end of
        the search, with the number of trials in which they are raised. The
        trials skipped because they raise an error, or because the first metric
        is NaN, are always reported, in a single warning.
    output_file : str, default None
        Filename or full path where optuna logging output should be saved. If
        `None`, logging output is not redirected.
    kwargs_create_study : dict, default None
        Additional keyword arguments passed to `optuna.create_study()`. If not
        provided, the direction is inferred from the first metric (see
        `metric`), and a `TPESampler(multivariate=True, group=True, seed=random_state)`
        sampler is used. If `direction` is passed, the order of `results` and
        the parameters selected with `return_best` follow it (a warning is
        raised if it contradicts the direction of the metric).
    kwargs_study_optimize : dict, default None
        Additional keyword arguments passed to `study.optimize()`.
        The trials whose evaluation raises an error, or whose first metric is
        NaN, are marked as failed and skipped, also when `catch` is passed (its
        errors are kept). An error in `search_space` stops the search. `n_jobs`
        is ignored with an `IgnoredArgumentWarning`: the trials are evaluated
        one at a time.

    Returns
    -------
    results : pandas DataFrame
        Results for each combination of parameters, sorted by the first metric.
        A `ValueError` is raised if no trial can be evaluated, or if the first
        metric is NaN in all of them (to inspect the study in that case, pass a
        `storage` in `kwargs_create_study`).

        - column trial_number: optuna trial number. Use
        `study.trials[trial_number]` to access the full optuna trial object.
        - column levels: levels evaluated in each trial.
        - column params: parameter configuration for each trial.
        - column metric: metric value estimated for each trial.
        - column n_evaluated: number of points that enter the metrics of each
        trial (true value and prediction not missing), summed over the levels.
        - additional columns with one column per searched parameter (expanded
        from `params`).
    study : optuna Study
        The optuna study object containing all optimization trials. Access the
        best trial via `study.best_trial`.

    """

    check_model_selection_forecaster(
        forecaster    = forecaster,
        function_name = 'bayesian_search_foundation'
    )

    if type(cv).__name__ != "TimeSeriesFold":
        raise TypeError(
            f"`cv` must be a `TimeSeriesFold` instance. Got {type(cv).__name__}. "
            f"`OneStepAheadFold` is not supported for `ForecasterFoundation`."
        )

    # NOTE: Checked before the search: inside it, the error of the
    # backtesting would only skip every trial. `exog` is checked as passed;
    # the backtesting checks it again once it is restricted to the series.
    forecaster.estimator._check_model_restored()
    if forecaster.allow_exog:
        check_past_only_exog_names(forecaster.past_only_exog, exog)

    forecaster_search = deepcopy_forecaster(forecaster)

    if aggregate_metric is None:
        aggregate_metric = ["weighted_average", "average", "pooling"]
    if isinstance(aggregate_metric, str):
        aggregate_metric = [aggregate_metric]
    allowed_aggregate_metrics = ["average", "weighted_average", "pooling"]
    if not set(aggregate_metric).issubset(allowed_aggregate_metrics):
        raise ValueError(
            f"Allowed `aggregate_metric` are: {allowed_aggregate_metrics}. "
            f"Got: {aggregate_metric}."
        )

    if not isinstance(metric, list):
        metric = [metric]
    metric = [
        _get_metric(metric=m) 
        if isinstance(m, str) 
        else add_y_train_argument(m)
        for m in metric
    ]
    metric_names = [(m if isinstance(m, str) else m.__name__) for m in metric]
    _check_metric_names_search(metric_names=metric_names)

    if isinstance(series, pd.Series):
        levels_resolved = [series.name]
    else:
        levels_resolved = _initialize_levels_model_selection_multiseries(
                              forecaster = forecaster_search,
                              series     = series,
                              levels     = levels,
                          )

    add_aggregated_metric = len(levels_resolved) > 1
    # NOTE: Columns of the metrics table of the backtesting, and rows selected
    # from it, in the order of the columns of the results.
    metric_columns = metric_names
    metrics_rows = aggregate_metric if add_aggregated_metric else [levels_resolved[0]]
    if add_aggregated_metric:
        metric_names = [
            f"{metric_name}__{aggregation}"
            for metric_name in metric_names
            for aggregation in aggregate_metric
        ]

    def _objective(
        trial,
        search_space          = search_space,
        forecaster_search     = forecaster_search,
        series                = series,
        cv                    = cv,
        exog                  = exog,
        levels                = levels_resolved,
        metric                = metric,
        metric_names          = metric_names,
        add_aggregated_metric = add_aggregated_metric,
        aggregate_metric      = aggregate_metric,
        verbose               = verbose,
        suppress_warnings     = suppress_warnings,
    ) -> float:

        search_warnings.set_candidate(trial.number)
        sample = search_space(trial)
        if sample.keys() != trial.params.keys():
            raise ValueError(
                f"`search_space` dict keys must match the names passed to "
                f"`trial.suggest_*()`.\n"
                f"  Dict keys    : {list(sample.keys())}\n"
                f"  Suggest names: {list(trial.params.keys())}"
            )

        adapter = forecaster_search.estimator.adapter
        _valid_params = set(adapter.get_params().keys())
        _invalid = set(sample.keys()) - _valid_params
        if _invalid:
            raise ValueError(
                f"The following keys in `search_space` are not valid parameters "
                f"for {type(adapter).__name__}: {sorted(_invalid)}. Valid "
                f"parameters are: {sorted(_valid_params)}."
            )

        forecaster_search.set_params(sample)

        try:
            metrics, _ = backtesting_foundation(
                forecaster            = forecaster_search,
                series                = series,
                cv                    = cv,
                exog                  = exog,
                levels                = levels,
                metric                = metric,
                add_aggregated_metric = add_aggregated_metric,
                verbose               = verbose,
                show_progress         = False,
                suppress_warnings     = suppress_warnings,
            )
        except Exception as e:
            raise _skip_trial(search_warnings, trial, error=e) from e

        if "levels" in metrics.columns:
            n_evaluated, _ = _get_n_evaluated_search_multiseries(
                                 metrics = metrics,
                                 row     = metrics_rows[0],
                                 levels  = levels
                             )
            metrics = pd.DataFrame(
                data    = [_select_metrics_search_multiseries(
                              metrics      = metrics,
                              metric_names = metric_columns,
                              rows         = metrics_rows
                          )],
                columns = metric_names,
            )
        else:
            n_evaluated = int(metrics[N_EVALUATED_NAME].iloc[0])
            metrics = pd.DataFrame(
                data    = [metrics[metric_columns].to_numpy().ravel()],
                columns = metric_names,
            )
        metrics = metrics.reset_index(drop=True)

        for m_name in metric_names:
            trial.set_user_attr(m_name, float(metrics.loc[0, m_name]))
        trial.set_user_attr(N_EVALUATED_NAME, n_evaluated)
        _check_trial_metric(
            search_warnings, trial, metric_names[0], metrics.loc[0, metric_names[0]]
        )

        return metrics.loc[0, metric_names[0]]

    kwargs_create_study = (
        kwargs_create_study.copy() if kwargs_create_study is not None else {}
    )
    if "direction" not in kwargs_create_study:
        kwargs_create_study["direction"] = _get_search_direction(
            metric=metric[0], forecaster=forecaster_search
        )
    if "sampler" not in kwargs_create_study:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*multivariate.*|.*group.*")
            kwargs_create_study["sampler"] = TPESampler(
                multivariate=True, group=True, seed=random_state
            )

    kwargs_study_optimize = (
        kwargs_study_optimize.copy() if kwargs_study_optimize is not None else {}
    )
    _warn_n_jobs_study_optimize(kwargs_study_optimize)
    if show_progress:
        kwargs_study_optimize["show_progress_bar"] = True
    else:
        kwargs_study_optimize.setdefault("show_progress_bar", False)

    if output_file is not None:
        optuna.logging.disable_default_handler()
        logger = logging.getLogger("optuna")
        logger.setLevel(logging.INFO)
        for handler in logger.handlers.copy():
            if isinstance(handler, logging.StreamHandler):
                logger.removeHandler(handler)
        handler = logging.FileHandler(output_file, mode="w")
        logger.addHandler(handler)
    else:
        logging.getLogger("optuna").setLevel(logging.WARNING)
        optuna.logging.disable_default_handler()

    study = optuna.create_study(**kwargs_create_study)
    direction = _check_study_direction(study=study, metric=metric[0])

    # NOTE: The warnings of the trials and of the refit are collected and
    # shown once at the end of the search, see `_SearchWarnings`. A study
    # loaded from storage can have trials of previous calls.
    search_warnings = _SearchWarnings(n_candidates=n_trials, candidate_name="trial")
    n_trials_previous = len(study.trials)
    try:
        with search_warnings:
            _optimize_study(
                study                 = study,
                objective             = _objective,
                n_trials              = n_trials,
                kwargs_study_optimize = kwargs_study_optimize,
                filter_logs           = output_file is None
            )
    finally:
        if output_file is not None:
            handler.close()
            logger.removeHandler(handler)

    _check_study_has_results(
        study             = study,
        metric_name       = metric_names[0],
        search_warnings   = search_warnings,
        n_trials_previous = n_trials_previous
    )

    trial_number_list = []
    params_list = []
    metrics_data = []
    for trial in study.get_trials(states=[TrialState.COMPLETE]):
        trial_number_list.append(trial.number)
        params_list.append(trial.params)
        metrics_data.append(
            {
                **{m_name: trial.user_attrs[m_name] for m_name in metric_names},
                # NOTE: A study loaded from storage can have trials of a
                # previous version without `n_evaluated`.
                N_EVALUATED_NAME: trial.user_attrs.get(N_EVALUATED_NAME, np.nan)
            }
        )

    results = pd.DataFrame(metrics_data, columns=[*metric_names, N_EVALUATED_NAME])
    results.insert(0, "trial_number", trial_number_list)
    results.insert(1, "levels", [levels_resolved] * len(results))
    results.insert(2, "params", params_list)
    results = (
        results.sort_values(
            by=metric_names[0], ascending=direction == "minimize"
        )
        .reset_index(drop=True)
    )
    results = pd.concat([results, results["params"].apply(pd.Series)], axis=1)

    if return_best:

        best_params = results.loc[0, "params"]
        best_metric = results.loc[0, metric_names[0]]

        # NOTE: Here we use the actual forecaster passed by the user
        forecaster.set_params(best_params)
        search_warnings.set_candidate(None)
        with search_warnings:
            forecaster.fit(series=series, exog=exog)

        if verbose:
            levels_print = (
                levels_resolved[:10] + ["..."] + levels_resolved[-10:]
                if len(levels_resolved) > 20
                else levels_resolved
            )
            print(
                f"`Forecaster` refitted using the best-found parameters, "
                f"and the whole data set: \n"
                f"  Parameters: {best_params}\n"
                f"  Backtesting metric: {best_metric}\n"
                f"  Levels: {levels_print}"
            )

    search_warnings.emit(n_candidates=len(study.trials) - n_trials_previous)

    return results, study


def grid_search_stats(
    forecaster: object,
    y: pd.Series,
    cv: TimeSeriesFold,
    param_grid: dict,
    metric: str | Callable | list[str | Callable],
    exog: pd.Series | pd.DataFrame | None = None,
    return_best: bool = True,
    n_jobs: int | str = 'auto',
    verbose: bool = False,
    show_progress: bool = True,
    suppress_warnings: bool = False,
    output_file: str | None = None
) -> pd.DataFrame:
    """
    Exhaustive search over specified parameter values for a ForecasterStats object.
    Validation is done using time series backtesting.
    
    Parameters
    ----------
    forecaster : ForecasterStats
        Forecaster model.
    y : pandas Series
        Training time series. 
    cv : TimeSeriesFold
        TimeSeriesFold object with the information needed to split the data into
        folds. Its `window_size` is taken from the forecaster, and the object
        passed is not modified. With estimators other than `Sarimax`,
        `refit` is set to `True`.
    param_grid : dict
        Dictionary with parameters names (`str`) as keys and lists of parameter
        settings to try as values.
    metric : str, Callable, list
        Metric used to quantify the goodness of fit of the model.
        
        - If `string`: name of the metric, for example `'mean_absolute_error'`
        or `'root_mean_squared_error'`. All accepted names are listed in
        https://skforecast.org/latest/user_guides/metrics.html.
        - If `Callable`: Function with arguments `y_true`, `y_pred` and `y_train`
        (Optional) that returns a float. `y_train` is the series before the
        first forecast origin. `mean_absolute_scaled_error` and
        `root_mean_squared_scaled_error` scale the error of each prediction
        with the one-step naive forecast over the observations before its own
        forecast origin, the same for every forecaster.
        - If `list`: List containing multiple strings and/or Callables.

        The first metric ranks the candidates. Scikit-learn metrics ending in
        `_score` are maximized and those ending in `_error`, `_loss` or
        `_deviance` are minimized. Other functions are minimized in regression
        and maximized in classification, unless their attribute
        `greater_is_better` is set (`True` or `False`).
    exog : pandas Series, pandas DataFrame, default None
        Exogenous variable/s included as predictor/s. Must have the same
        number of observations as `y` and should be aligned so that y[i] is
        regressed on exog[i].
    return_best : bool, default True
        Refit the `forecaster` using the best found parameters on the whole data.
    n_jobs : int, 'auto', default 'auto'
        The number of jobs to run in parallel, never more than the number of
        folds. If negative, the rule of joblib is used: `cpu_count() + 1 + n_jobs`
        jobs (`-1` uses all the cores, `-2` all but one), at least 1. It cannot be
        `0`. If 'auto', `n_jobs` is set using the function
        skforecast.model_selection._utils.select_n_jobs_backtesting.
    verbose : bool, default False
        Print number of folds used for cv or backtesting.
    show_progress : bool, default True
        Whether to show a progress bar.
    suppress_warnings : bool, default False
        If `True`, skforecast warnings will be suppressed during the hyperparameter 
        search. See skforecast.exceptions.warn_skforecast_categories for more
        information.
        Otherwise, the warnings of the candidates are shown once, at the end
        of the search, with the number of candidates in which they are
        raised. The candidates skipped because they raise an error are always
        reported, in a single warning.
    output_file : str, default None
        Specifies the filename or full path where the results should be saved. 
        The results will be saved in a tab-separated values (TSV) format. If 
        `None`, the results will not be saved to a file.

    Returns
    -------
    results : pandas DataFrame
        Results for each combination of parameters.
        A `ValueError` is raised if no candidate can be evaluated, or if the first
        metric is NaN in all of them.

        - column params: parameters configuration for each iteration.
        - column metric: metric value estimated for each iteration.
        - column n_evaluated: number of points that enter the metrics of each
        iteration (true value and prediction not missing).
        - additional n columns with param = value.
    
    """

    check_model_selection_forecaster(
        forecaster    = forecaster,
        function_name = 'grid_search_stats'
    )

    param_grid = list(ParameterGrid(param_grid))

    results = _evaluate_grid_hyperparameters_stats(
        forecaster        = forecaster,
        y                 = y,
        cv                = cv,
        param_grid        = param_grid,
        metric            = metric,
        exog              = exog,
        return_best       = return_best,
        n_jobs            = n_jobs,
        verbose           = verbose,
        suppress_warnings = suppress_warnings,
        show_progress     = show_progress,
        output_file       = output_file
    )

    return results


def random_search_stats(
    forecaster: object,
    y: pd.Series,
    cv: TimeSeriesFold,
    param_distributions: dict,
    metric: str | Callable | list[str | Callable],
    exog: pd.Series | pd.DataFrame | None = None,
    n_iter: int = 10,
    random_state: int = 123,
    return_best: bool = True,
    n_jobs: int | str = 'auto',
    verbose: bool = False,
    show_progress: bool = True,
    suppress_warnings: bool = False,
    output_file: str | None = None
) -> pd.DataFrame:
    """
    Random search over specified parameter values or distributions for a ForecasterStats 
    object. Validation is done using time series backtesting.
    
    Parameters
    ----------
    forecaster : ForecasterStats
        Forecaster model.
    y : pandas Series
        Training time series. 
    cv : TimeSeriesFold
        TimeSeriesFold object with the information needed to split the data into
        folds. Its `window_size` is taken from the forecaster, and the object
        passed is not modified. With estimators other than `Sarimax`,
        `refit` is set to `True`.
    param_distributions : dict
        Dictionary with parameters names (`str`) as keys and 
        distributions or lists of parameters to try.
    metric : str, Callable, list
        Metric used to quantify the goodness of fit of the model.
        
        - If `string`: name of the metric, for example `'mean_absolute_error'`
        or `'root_mean_squared_error'`. All accepted names are listed in
        https://skforecast.org/latest/user_guides/metrics.html.
        - If `Callable`: Function with arguments `y_true`, `y_pred` and `y_train`
        (Optional) that returns a float. `y_train` is the series before the
        first forecast origin. `mean_absolute_scaled_error` and
        `root_mean_squared_scaled_error` scale the error of each prediction
        with the one-step naive forecast over the observations before its own
        forecast origin, the same for every forecaster.
        - If `list`: List containing multiple strings and/or Callables.

        The first metric ranks the candidates. Scikit-learn metrics ending in
        `_score` are maximized and those ending in `_error`, `_loss` or
        `_deviance` are minimized. Other functions are minimized in regression
        and maximized in classification, unless their attribute
        `greater_is_better` is set (`True` or `False`).
    exog : pandas Series, pandas DataFrame, default None
        Exogenous variable/s included as predictor/s. Must have the same
        number of observations as `y` and should be aligned so that y[i] is
        regressed on exog[i].
    n_iter : int, default 10
        Number of parameter settings that are sampled. 
        n_iter trades off runtime vs quality of the solution.
    random_state : int, default 123
        Sets a seed to the random sampling for reproducible output.
    return_best : bool, default True
        Refit the `forecaster` using the best found parameters on the whole data.
    n_jobs : int, 'auto', default 'auto'
        The number of jobs to run in parallel, never more than the number of
        folds. If negative, the rule of joblib is used: `cpu_count() + 1 + n_jobs`
        jobs (`-1` uses all the cores, `-2` all but one), at least 1. It cannot be
        `0`. If 'auto', `n_jobs` is set using the function
        skforecast.model_selection._utils.select_n_jobs_backtesting.
    verbose : bool, default False
        Print number of folds used for cv or backtesting.
    show_progress : bool, default True
        Whether to show a progress bar.
    suppress_warnings : bool, default False
        If `True`, skforecast warnings will be suppressed during the hyperparameter 
        search. See skforecast.exceptions.warn_skforecast_categories for more
        information.
        Otherwise, the warnings of the candidates are shown once, at the end
        of the search, with the number of candidates in which they are
        raised. The candidates skipped because they raise an error are always
        reported, in a single warning.
    output_file : str, default None
        Specifies the filename or full path where the results should be saved. 
        The results will be saved in a tab-separated values (TSV) format. If 
        `None`, the results will not be saved to a file.

    Returns
    -------
    results : pandas DataFrame
        Results for each combination of parameters.
        A `ValueError` is raised if no candidate can be evaluated, or if the first
        metric is NaN in all of them.

        - column params: parameters configuration for each iteration.
        - column metric: metric value estimated for each iteration.
        - column n_evaluated: number of points that enter the metrics of each
        iteration (true value and prediction not missing).
        - additional n columns with param = value.
    
    """

    check_model_selection_forecaster(
        forecaster    = forecaster,
        function_name = 'random_search_stats'
    )

    param_grid = _sample_param_grid(
                     param_distributions = param_distributions,
                     n_iter              = n_iter,
                     random_state        = random_state,
                     grid_search_name    = 'grid_search_stats',
                     lags_grid           = False
                 )

    results = _evaluate_grid_hyperparameters_stats(
        forecaster        = forecaster,
        y                 = y,
        cv                = cv,
        param_grid        = param_grid,
        metric            = metric,
        exog              = exog,
        return_best       = return_best,
        n_jobs            = n_jobs,
        verbose           = verbose,
        suppress_warnings = suppress_warnings,
        show_progress     = show_progress,
        output_file       = output_file
    )

    return results


@manage_warnings
def _evaluate_grid_hyperparameters_stats(
    forecaster: object,
    y: pd.Series,
    cv: TimeSeriesFold,
    param_grid: dict,
    metric: str | Callable | list[str | Callable],
    exog: pd.Series | pd.DataFrame | None = None,
    return_best: bool = True,
    n_jobs: int | str = 'auto',
    verbose: bool = False,
    show_progress: bool = True,
    suppress_warnings: bool = False,
    output_file: str | None = None
) -> pd.DataFrame:
    """
    Evaluate parameter values for a Forecaster object using time series backtesting.
    
    Parameters
    ----------
    forecaster : ForecasterStats
        Forecaster model.
    y : pandas Series
        Training time series. 
    cv : TimeSeriesFold
        TimeSeriesFold object with the information needed to split the data into
        folds. Its `window_size` is taken from the forecaster, and the object
        passed is not modified. With estimators other than `Sarimax`,
        `refit` is set to `True`.
    param_grid : dict
        Dictionary with parameters names (`str`) as keys and lists of parameter
        settings to try as values.
    metric : str, Callable, list
        Metric used to quantify the goodness of fit of the model.
        
        - If `string`: name of the metric, for example `'mean_absolute_error'`
        or `'root_mean_squared_error'`. All accepted names are listed in
        https://skforecast.org/latest/user_guides/metrics.html.
        - If `Callable`: Function with arguments `y_true`, `y_pred` and `y_train`
        (Optional) that returns a float. `y_train` is the series before the
        first forecast origin. `mean_absolute_scaled_error` and
        `root_mean_squared_scaled_error` scale the error of each prediction
        with the one-step naive forecast over the observations before its own
        forecast origin, the same for every forecaster.
        - If `list`: List containing multiple strings and/or Callables.

        The first metric ranks the candidates. Scikit-learn metrics ending in
        `_score` are maximized and those ending in `_error`, `_loss` or
        `_deviance` are minimized. Other functions are minimized in regression
        and maximized in classification, unless their attribute
        `greater_is_better` is set (`True` or `False`).
    exog : pandas Series, pandas DataFrame, default None
        Exogenous variable/s included as predictor/s. Must have the same
        number of observations as `y` and should be aligned so that y[i] is
        regressed on exog[i].
    return_best : bool, default True
        Refit the `forecaster` using the best found parameters on the whole data.
    n_jobs : int, 'auto', default 'auto'
        The number of jobs to run in parallel, never more than the number of
        folds. If negative, the rule of joblib is used: `cpu_count() + 1 + n_jobs`
        jobs (`-1` uses all the cores, `-2` all but one), at least 1. It cannot be
        `0`. If 'auto', `n_jobs` is set using the function
        skforecast.model_selection._utils.select_n_jobs_backtesting.
    verbose : bool, default False
        Print number of folds used for cv or backtesting.
    show_progress : bool, default True
        Whether to show a progress bar.
    suppress_warnings: bool, default False
        If `True`, skforecast warnings will be suppressed during the backtesting 
        process. See skforecast.exceptions.warn_skforecast_categories for more
        information.
        Otherwise, the warnings of the candidates are shown once, at the end
        of the search, with the number of candidates in which they are
        raised. The candidates skipped because they raise an error are always
        reported, in a single warning.
    output_file : str, default None
        Specifies the filename or full path where the results should be saved. 
        The results will be saved in a tab-separated values (TSV) format. If 
        `None`, the results will not be saved to a file.

    Returns
    -------
    results : pandas DataFrame
        Results for each combination of parameters.
        A `ValueError` is raised if no candidate can be evaluated, or if the first
        metric is NaN in all of them.

        - column params: parameters configuration for each iteration.
        - column metric: metric value estimated for each iteration.
        - column n_evaluated: number of points that enter the metrics of each
        iteration (true value and prediction not missing).
        - additional n columns with param = value.

    """

    if forecaster.n_estimators != 1:
        raise ValueError(
            f"Hyperparameter search with `ForecasterStats` is only available when "
            f"the forecaster contains a single estimator. Got {forecaster.n_estimators} "
            f"estimators: {forecaster.estimator_ids}. Initialize `ForecasterStats` with a single "
            f"estimator to perform hyperparameter search."
        )

    if return_best and exog is not None and (len(exog) != len(y)):
        raise ValueError(
            f"`exog` must have same number of samples as `y`. "
            f"length `exog`: ({len(exog)}), length `y`: ({len(y)})"
        )

    # NOTE: An invalid `n_jobs` would make every candidate fail with the same
    # error, so it is checked once here instead of skipping each candidate.
    if n_jobs != 'auto':
        _resolve_n_jobs(n_jobs)

    forecaster_search = deepcopy_forecaster(forecaster)

    if not isinstance(metric, list):
        metric = [metric]
    metric = [
        _get_metric(metric=m)
        if isinstance(m, str)
        else add_y_train_argument(m)
        for m in metric
    ]
    metric_names = [(m if isinstance(m, str) else m.__name__) for m in metric]
    _check_metric_names_search(metric_names=metric_names)
    metric_dict = {metric_name: [] for metric_name in metric_names}

    if verbose:
        print(f"Number of models compared: {len(param_grid)}.")

    if show_progress:
        param_grid = tqdm(param_grid, desc='params grid', position=0)
    
    if output_file is not None and os.path.isfile(output_file):
        os.remove(output_file)
    
    # NOTE: The warnings of the candidates and of the refit are collected and
    # shown once at the end of the search, see `_SearchWarnings`.
    search_warnings = _SearchWarnings(n_candidates=len(param_grid))
    with search_warnings:

        candidate = 0
        params_list = []
        n_evaluated_list = []
        for params in param_grid:

            candidate += 1
            search_warnings.set_candidate(candidate)
            try:
                forecaster_search.set_params(params)
                metric_values = backtesting_stats(
                                    forecaster        = forecaster_search,
                                    y                 = y,
                                    cv                = cv,
                                    metric            = metric,
                                    exog              = exog,
                                    alpha             = None,
                                    interval          = None,
                                    freeze_params     = True,
                                    n_jobs            = n_jobs,
                                    verbose           = verbose,
                                    show_progress     = False,
                                    suppress_warnings = suppress_warnings
                                )[0]
            except Exception as e:
                search_warnings.add_skipped(lags=None, params=params, error=e)
                continue
        
            n_evaluated = int(metric_values.loc[0, N_EVALUATED_NAME])
            metric_values = metric_values.loc[0, list(metric_dict)].to_list()
        
            params_list.append(params)
            n_evaluated_list.append(n_evaluated)
            for m, m_value in zip(metric, metric_values):
                m_name = m if isinstance(m, str) else m.__name__
                metric_dict[m_name].append(m_value)
        
            if output_file is not None:
                header = [
                    'params', *metric_dict.keys(), N_EVALUATED_NAME, *params.keys()
                ]
                row = [params, *metric_values, n_evaluated, *params.values()]
                if not os.path.isfile(output_file):
                    with open(output_file, 'w', newline='') as f:
                        f.write('\t'.join(header) + '\n')
                        f.write('\t'.join([str(r) for r in row]) + '\n')
                else:
                    with open(output_file, 'a', newline='') as f:
                        f.write('\t'.join([str(r) for r in row]) + '\n')

    _check_search_has_results(
        metric_values   = metric_dict[metric_names[0]],
        metric_name     = metric_names[0],
        search_warnings = search_warnings
    )

    results = pd.DataFrame({
                  'params': params_list,
                  **metric_dict,
                  N_EVALUATED_NAME: n_evaluated_list
              })
    
    direction = _get_search_direction(metric=metric[0], forecaster=forecaster_search)
    results = (
        results
        .sort_values(by=list(metric_dict.keys())[0], ascending=direction == 'minimize')
        .reset_index(drop=True)
    )
    results = pd.concat([results, results['params'].apply(pd.Series)], axis=1)

    if return_best:
        
        best_params = results.loc[0, 'params']
        best_metric = results.loc[0, list(metric_dict.keys())[0]]
        forecaster.set_params(best_params)
        search_warnings.set_candidate(None)
        with search_warnings:
            forecaster.fit(y=y, exog=exog, suppress_warnings=suppress_warnings)
        
        if verbose:
            print(
                f"`Forecaster` refitted using the best-found parameters, "
                f"and the whole data set: \n"
                f"  Parameters: {best_params}\n"
                f"  Backtesting metric: {best_metric}\n"
            )
            
    search_warnings.emit()

    return results


@manage_warnings
def grid_search_equivalent_date(
    forecaster: object,
    y: pd.Series,
    cv: TimeSeriesFold,
    param_grid: dict | list[dict],
    metric: str | Callable | list[str | Callable],
    return_best: bool = True,
    n_jobs: int | str = 'auto',
    verbose: bool = False,
    show_progress: bool = True,
    suppress_warnings: bool = False,
    output_file: str | None = None
) -> pd.DataFrame:
    """
    Search over specified configurations for a ForecasterEquivalentDate object.
    Validation is done using time series backtesting.

    The parameters `offset` and `n_offsets` are coupled: together they define the
    window used to build the equivalent-date prediction. A third parameter,
    `agg_func`, controls how the `n_offsets` values are aggregated into the
    prediction (when `n_offsets > 1`) and can be searched as well. For this
    reason, `param_grid` accepts two forms:

    - `dict`: parameter names as keys and lists of values to try. All
    combinations (Cartesian product) are evaluated. Useful when the combinations
    are meaningful, for example sweeping `agg_func` over a set of `offset` values.
    - `list` of `dict`: each dictionary defines one explicit configuration (one
    run) and no Cartesian product is computed. Values must be scalar. To evaluate
    several values of a parameter, add one dictionary per configuration, for
    example `[{'offset': 7, 'n_offsets': 2, 'agg_func': np.mean},
    {'offset': 7, 'n_offsets': 2, 'agg_func': np.median}]`. Each dictionary may
    include an optional `alias` key (`str`) to label the configuration in the
    results; the alias is not passed to the forecaster.

    Parameters
    ----------
    forecaster : ForecasterEquivalentDate
        Forecaster model.
    y : pandas Series
        Training time series.
    cv : TimeSeriesFold
        TimeSeriesFold object with the information needed to split the data into
        folds. Its `window_size` is taken from the forecaster, and the object
        passed is not modified.
    param_grid : dict, list
        Configurations to try. Valid parameter names are `offset`, `n_offsets`
        and `agg_func`.

        - If `dict`: parameter names (`str`) as keys and lists of settings to try
        as values. All combinations are evaluated (Cartesian product).
        For example, `{'offset': [1, 7], 'n_offsets': [1, 2], 'agg_func': [np.mean, np.median]}`.
        - If `list`: each element is a dictionary defining a single configuration
        with scalar values (one run per dictionary). Each dictionary may include 
        an optional `alias` key (`str`) to label the configuration in the results. 
        For example,
        `[{'alias': '7-day moving average', 'offset': 1, 'n_offsets': 7, 'agg_func': np.mean}, 
        {'alias': 'mean of lag-7 and lag-14', 'offset': 7, 'n_offsets': 2, 'agg_func': np.mean}]`.
    metric : str, Callable, list
        Metric used to quantify the goodness of fit of the model.

        - If `string`: name of the metric, for example `'mean_absolute_error'`
        or `'root_mean_squared_error'`. All accepted names are listed in
        https://skforecast.org/latest/user_guides/metrics.html.
        - If `Callable`: Function with arguments `y_true`, `y_pred` and `y_train`
        (Optional) that returns a float. `y_train` is the series before the
        first forecast origin. `mean_absolute_scaled_error` and
        `root_mean_squared_scaled_error` scale the error of each prediction
        with the one-step naive forecast over the observations before its own
        forecast origin, the same for every forecaster.
        - If `list`: List containing multiple strings and/or Callables.

        The first metric ranks the candidates. Scikit-learn metrics ending in
        `_score` are maximized and those ending in `_error`, `_loss` or
        `_deviance` are minimized. Other functions are minimized in regression
        and maximized in classification, unless their attribute
        `greater_is_better` is set (`True` or `False`).
    return_best : bool, default True
        Refit the `forecaster` using the best found configuration on the whole data.
    n_jobs : int, 'auto', default 'auto'
        The number of jobs to run in parallel, never more than the number of
        folds. If negative, the rule of joblib is used: `cpu_count() + 1 + n_jobs`
        jobs (`-1` uses all the cores, `-2` all but one), at least 1. It cannot be
        `0`. If 'auto', `n_jobs` is set using the function
        skforecast.model_selection._utils.select_n_jobs_backtesting.
    verbose : bool, default False
        Print number of folds used for cv or backtesting.
    show_progress : bool, default True
        Whether to show a progress bar.
    suppress_warnings : bool, default False
        If `True`, skforecast warnings will be suppressed during the search.
        See skforecast.exceptions.warn_skforecast_categories for more information.
        Otherwise, the warnings of the candidates are shown once, at the end
        of the search, with the number of candidates in which they are
        raised. The candidates skipped because they raise an error are always
        reported, in a single warning.
    output_file : str, default None
        Specifies the filename or full path where the results should be saved.
        The results will be saved in a tab-separated values (TSV) format. If
        `None`, the results will not be saved to a file.

    Returns
    -------
    results : pandas DataFrame
        Results for each configuration.
        A `ValueError` is raised if no candidate can be evaluated, or if the first
        metric is NaN in all of them.

        - column alias: configuration label, only present as the first column if
        `param_grid` is a list and at least one configuration defines an `alias`.
        - column params: parameters configuration for each iteration.
        - column metric: metric value estimated for each iteration.
        - column n_evaluated: number of points that enter the metrics of each
        iteration (true value and prediction not missing).
        - additional n columns with param = value.

    """

    check_model_selection_forecaster(
        forecaster    = forecaster,
        function_name = 'grid_search_equivalent_date'
    )

    if type(cv).__name__ != 'TimeSeriesFold':
        raise TypeError(
            f"`cv` must be an instance of `TimeSeriesFold`. Got {type(cv).__name__}."
        )

    # NOTE: An invalid `n_jobs` would make every candidate fail with the same
    # error, so it is checked once here instead of skipping each candidate.
    if n_jobs != 'auto':
        _resolve_n_jobs(n_jobs)

    if isinstance(param_grid, dict):
        if 'alias' in param_grid:
            raise ValueError(
                "`alias` is only supported when `param_grid` is a list of "
                "configurations, not when `param_grid` is a dict."
            )
        param_grid = list(ParameterGrid(param_grid))
        alias_grid = [None] * len(param_grid)
    elif isinstance(param_grid, list):
        param_grid_clean = []
        alias_grid = []
        for config in param_grid:
            if not isinstance(config, dict):
                raise TypeError(
                    f"When `param_grid` is a list, each element must be a dict "
                    f"of parameters. Got {type(config).__name__}."
                )
            config = config.copy()
            alias = config.pop('alias', None)
            list_valued_params = [
                k for k, v in config.items()
                if isinstance(v, (list, np.ndarray))
            ]
            if list_valued_params:
                raise ValueError(
                    f"When `param_grid` is a list, each dictionary must define a "
                    f"single configuration with scalar values. Parameters "
                    f"{list_valued_params} have list values. To evaluate multiple "
                    f"values, either use the dict form of `param_grid` (Cartesian "
                    f"product) or add one dictionary per configuration."
                )
            param_grid_clean.append(config)
            alias_grid.append(alias)
        param_grid = param_grid_clean
    else:
        raise TypeError(
            f"`param_grid` must be a dict or a list of dicts. "
            f"Got {type(param_grid).__name__}."
        )

    use_alias = any(alias is not None for alias in alias_grid)

    forecaster_search = deepcopy_forecaster(forecaster)

    if not isinstance(metric, list):
        metric = [metric]
    metric = [
        _get_metric(metric=m)
        if isinstance(m, str)
        else add_y_train_argument(m)
        for m in metric
    ]
    metric_names = [(m if isinstance(m, str) else m.__name__) for m in metric]
    _check_metric_names_search(metric_names=metric_names)
    metric_dict = {metric_name: [] for metric_name in metric_names}

    if verbose:
        print(f"Number of models compared: {len(param_grid)}.")

    param_alias_grid = list(zip(param_grid, alias_grid))
    if show_progress:
        param_alias_grid = tqdm(param_alias_grid, desc='params grid', position=0)

    if output_file is not None and os.path.isfile(output_file):
        os.remove(output_file)

    # NOTE: The warnings of the candidates and of the refit are collected and
    # shown once at the end of the search, see `_SearchWarnings`.
    search_warnings = _SearchWarnings(n_candidates=len(param_grid))
    with search_warnings:

        candidate = 0
        params_list = []
        alias_list = []
        n_evaluated_list = []
        for params, alias in param_alias_grid:

            candidate += 1
            search_warnings.set_candidate(candidate)
            try:
                forecaster_search.set_params(params)
                metric_values = backtesting_forecaster(
                                    forecaster        = forecaster_search,
                                    y                 = y,
                                    cv                = cv,
                                    metric            = metric,
                                    exog              = None,
                                    interval          = None,
                                    n_jobs            = n_jobs,
                                    verbose           = verbose,
                                    show_progress     = False,
                                    suppress_warnings = suppress_warnings
                                )[0]
            except Exception as e:
                search_warnings.add_skipped(lags=None, params=params, error=e)
                continue

            n_evaluated = int(metric_values.loc[0, N_EVALUATED_NAME])
            metric_values = metric_values.loc[0, list(metric_dict)].to_list()

            params_list.append(params)
            alias_list.append(alias)
            n_evaluated_list.append(n_evaluated)
            for m, m_value in zip(metric, metric_values):
                m_name = m if isinstance(m, str) else m.__name__
                metric_dict[m_name].append(m_value)

            if output_file is not None:
                header = ['alias'] if use_alias else []
                header += [
                    'params', *metric_dict.keys(), N_EVALUATED_NAME, *params.keys()
                ]
                row = [alias] if use_alias else []
                row += [
                    params,
                    *metric_values,
                    n_evaluated,
                    *[v.__name__ if callable(v) else v for v in params.values()]
                ]
                if not os.path.isfile(output_file):
                    with open(output_file, 'w', newline='') as f:
                        f.write('\t'.join(header) + '\n')
                        f.write('\t'.join([str(r) for r in row]) + '\n')
                else:
                    with open(output_file, 'a', newline='') as f:
                        f.write('\t'.join([str(r) for r in row]) + '\n')

    _check_search_has_results(
        metric_values   = metric_dict[metric_names[0]],
        metric_name     = metric_names[0],
        search_warnings = search_warnings
    )

    results = pd.DataFrame({
                  'params': params_list,
                  **metric_dict,
                  N_EVALUATED_NAME: n_evaluated_list
              })
    if use_alias:
        results.insert(0, 'alias', alias_list)

    direction = _get_search_direction(metric=metric[0], forecaster=forecaster_search)
    results = (
        results
        .sort_values(by=list(metric_dict.keys())[0], ascending=direction == 'minimize')
        .reset_index(drop=True)
    )
    expanded_params = results['params'].apply(pd.Series)
    expanded_params = expanded_params.map(
        lambda v: v.__name__ if callable(v) else v
    )
    results = pd.concat([results, expanded_params], axis=1)

    if return_best:

        best_params = results.loc[0, 'params']
        best_metric = results.loc[0, list(metric_dict.keys())[0]]

        # NOTE: Here we use the actual forecaster passed by the user
        forecaster.set_params(best_params)
        search_warnings.set_candidate(None)
        with search_warnings:
            forecaster.fit(
                y                         = y,
                store_in_sample_residuals = True,
                suppress_warnings         = suppress_warnings
            )

        if verbose:
            print(
                f"`Forecaster` refitted using the best-found parameters, "
                f"and the whole data set: \n"
                f"  Parameters: {best_params}\n"
                f"  Backtesting metric: {best_metric}\n"
            )

    search_warnings.emit()

    return results
