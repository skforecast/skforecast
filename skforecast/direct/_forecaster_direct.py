################################################################################
#                               ForecasterDirect                               #
#                                                                              #
# This work by skforecast team is licensed under the BSD 3-Clause License.     #
################################################################################


from __future__ import annotations
from typing import Callable, Any
import warnings
import sys
import numpy as np
import pandas as pd
import inspect
from copy import copy
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder
from joblib import Parallel, delayed

from .. import __version__
from ..base import ForecasterBase
from ..exceptions import (
    DataTransformationWarning,
    ResidualsUsageWarning
)
from ..utils import _pandas_compat as compat
from ..utils import (
    _all_samples_removed_message,
    _exog_to_numpy,
    _prefers_c_contiguous_X,
    _warn_nan_training_rows_direct,
    initialize_lags,
    initialize_window_features,
    initialize_weights,
    check_select_fit_kwargs,
    check_y,
    check_exog,
    check_extract_values_and_index,
    get_exog_dtypes,
    check_exog_dtypes,
    prepare_steps_direct,
    check_predict_input,
    check_residuals_input,
    check_residuals_per_bin,
    check_interval,
    input_to_frame,
    exog_to_direct_numpy,
    expand_index,
    transform_numpy,
    transform_dataframe,
    select_n_jobs_fit_forecaster,
    _resolve_n_jobs,
    _escape_control_chars,
    _escape_html,
    get_style_repr_html,
    _build_predict_function,
    _check_differentiation_last_values,
    _NonFinitePredictorsError,
    manage_warnings,
    configure_estimator_categorical_features,
    cast_catboost_categorical_columns,
    _get_catboost_cat_feature_indices,
    scale_correction_factor_differentiation
)
from ..preprocessing import TimeSeriesDifferentiator, QuantileBinner


def _fit_one_step_estimator(
    forecaster: object,
    estimator: object,
    X_train_autoreg: np.ndarray,
    X_train_exog: np.ndarray | None,
    X_train_calendar: np.ndarray | None,
    y_train: dict,
    train_index: dict,
    X_train_features_names_out_: list[str],
    step: int
) -> tuple[int, object, np.ndarray, np.ndarray | None]:
    """
    Fit a single estimator for a given step of a direct forecaster.

    Defined at module level (instead of as a nested closure) so that
    `joblib.Parallel` can serialize it efficiently with `pickle` rather
    than `cloudpickle`, avoiding unnecessary closure overhead.

    Parameters
    ----------
    forecaster : object
        Forecaster instance (ForecasterDirect or ForecasterDirectMultiVariate).
    estimator : object
        Estimator to be fitted.
    X_train_autoreg : numpy ndarray
        Autoregressive features (lags + window features) created with the
        `_create_train_X_y` method.
    X_train_exog : numpy ndarray, None
        Processed exogenous variables without direct expansion created with
        the `_create_train_X_y` method. `None` if no exogenous variables.
    X_train_calendar : numpy ndarray, None
        Calendar features without direct expansion created with the
        `_create_train_X_y` method. `None` if no calendar features.
    y_train : dict
        Dict created with the `_create_train_X_y` method, y_train.
    train_index : dict
        Dict created with the `_create_train_X_y` method, train_index.
    X_train_features_names_out_ : list[str]
        List created with the `_create_train_X_y` method, X_train_features_names_out_.
    step : int
        Step of the forecaster to be fitted.

    Returns
    -------
    step : int
        Step number.
    estimator : object
        Fitted estimator.
    y_train_step : numpy ndarray
        Target values for the step after NaN filtering.
    y_pred_step : numpy ndarray, None
        Predicted values for the step (only if probabilistic mode is active).

    """

    X_train_step, y_train_step = forecaster._create_train_X_y_step(
                                     X_train_autoreg  = X_train_autoreg,
                                     X_train_exog     = X_train_exog,
                                     X_train_calendar = X_train_calendar,
                                     y_train          = y_train,
                                     step             = step,
                                 )
    X_train_step, y_train_step, train_index_step = (
        forecaster._filter_nan_X_y_step(
            X_train_step     = X_train_step,
            y_train_step     = y_train_step,
            train_index_step = train_index[step],
        )
    )
    sample_weight = forecaster.create_sample_weights(X_train=train_index_step)

    if forecaster.categorical_features is not None:
        fit_kwargs = configure_estimator_categorical_features(
                         estimator                      = estimator,
                         categorical_features_names_in_ = forecaster.categorical_features_names_in_,
                         X_train_features_names_out_    = X_train_features_names_out_,
                         fit_kwargs                     = {**forecaster.fit_kwargs}
                     )
    else:
        fit_kwargs = {**forecaster.fit_kwargs}

    X_train_step = cast_catboost_categorical_columns(
        X=X_train_step, fit_kwargs=fit_kwargs, estimator=estimator
    )

    if sample_weight is not None:
        estimator.fit(
            X             = X_train_step,
            y             = y_train_step,
            sample_weight = sample_weight,
            **fit_kwargs
        )
    else:
        estimator.fit(
            X = X_train_step,
            y = y_train_step,
            **fit_kwargs
        )

    # NOTE: This is done to save time during fit in functions such as backtesting()
    y_pred_step = None
    if forecaster._probabilistic_mode is not False:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="X does not have valid feature names",
                category=UserWarning
            )
            y_pred_step = estimator.predict(X_train_step)

    return step, estimator, y_train_step, y_pred_step


class ForecasterDirect(ForecasterBase):
    """
    This class turns any estimator compatible with the scikit-learn API into an
    autoregressive direct multi-step forecaster. A separate model is created for
    each forecast time step. See documentation for more details.
    
    Parameters
    ----------
    estimator : estimator or pipeline compatible with the scikit-learn API
        An instance of an estimator or pipeline compatible with the scikit-learn API.
    steps : int
        Maximum number of future steps the forecaster will predict when using
        method `predict()`. Since a different model is created for each step,
        this value should be defined before training.
    lags : int, list, numpy ndarray, range, default None
        Lags used as predictors. Index starts at 1, so lag 1 is equal to t-1.
    
        - `int`: include lags from 1 to `lags` (included).
        - `list`, `1d numpy ndarray` or `range`: include only lags present in 
        `lags`, all elements must be int.
        - `None`: no lags are included as predictors. 
    window_features : object, list, default None
        Instance or list of instances used to create window features. Window features
        are created from the original time series and are included as predictors.
        Skforecast provides the `RollingFeatures` class, but a custom object can
        also be passed as long as it implements the required interface.
    calendar_features : object, default None
        Instance of `CalendarFeatures` used to create calendar features from the
        datetime index. Calendar features are included as predictors and are
        generated automatically during both training and prediction. Only supported 
        when the index of the input data is a `pandas.DatetimeIndex`.
        **New in version 0.23.0**
    transformer_y : object transformer (preprocessor), default None
        An instance of a transformer (preprocessor) compatible with the scikit-learn
        preprocessing API with methods: fit, transform, fit_transform and inverse_transform.
        ColumnTransformers are not allowed since they do not have inverse_transform method.
        The transformation is applied to `y` before training the forecaster. 
    transformer_exog : object transformer (preprocessor), default None
        An instance of a transformer (preprocessor) compatible with the scikit-learn
        preprocessing API. The transformation is applied to `exog` before training the
        forecaster. `inverse_transform` is not available when using ColumnTransformers.
    categorical_features : str, list, default 'auto'
        Specifies which exogenous variables should be treated as categorical
        features. Categorical features are encoded using an `OrdinalEncoder`
        internally managed by the forecaster. If the estimator supports
        categorical features natively (LightGBM, CatBoost, XGBoost and
        scikit-learn HistGradientBoosting), it is also configured to treat
        them as categorical. This is not done when the estimator is a
        scikit-learn Pipeline, since its previous steps may transform the
        columns: the categorical features reach its last step with their
        ordinal encoding, as numeric columns.

        - If `'auto'`: after applying `transformer_exog`, any column with a
        non-numeric dtype is treated as categorical.
        - If `list`: a list of column names to be treated as categorical.
        - If `None`: no categorical encoding is applied internally.
        **New in version 0.22.0**
    weight_func : Callable, default None
        Function that defines the individual weights for each sample based on the
        index. For example, a function that assigns a lower weight to certain dates.
        Ignored if `estimator` does not have the argument `sample_weight` in its `fit`
        method. The resulting `sample_weight` cannot have negative values.
    differentiation : int, default None
        Order of differencing applied to the time series before training the forecaster.
        If `None`, no differencing is applied. The order of differentiation is the number
        of times the differencing operation is applied to a time series. Differencing
        involves computing the differences between consecutive data points in the series.
        Before returning a prediction, the differencing operation is reversed.
    dropna_from_series : bool, default False
        Determine whether NaN detected in the training matrices will be dropped.
        Relevant when `y` or `exog` contain interspersed NaN values.

        - If `True`, drop NaNs in `X_train` and same rows in `y_train`.
        - If `False`, leave NaNs in `X_train` and warn the user.
        **New in version 0.22.0**
    fit_kwargs : dict, default None
        Additional arguments to be passed to the `fit` method of the estimator.
    binner_kwargs : dict, default None
        Additional arguments to pass to the `QuantileBinner` used to discretize 
        the residuals into k bins according to the predicted values associated 
        with each residual. Available arguments are: `n_bins`, `method`, `subsample`,
        `random_state` and `dtype`. Argument `method` is passed internally to the
        function `numpy.percentile`.
    n_jobs : int, 'auto', default `'auto'`
        The number of jobs to run in parallel. If negative, the rule of joblib is
        used: `cpu_count() + 1 + n_jobs` jobs (`-1` uses all the cores, `-2` all
        but one), at least 1. It cannot be `0`. If 'auto', `n_jobs` is set using
        the function skforecast.utils.select_n_jobs_fit_forecaster.
    forecaster_id : str, int, default None
        Name used as an identifier of the forecaster.
    
    Attributes
    ----------
    estimator : estimator or pipeline compatible with the scikit-learn API
        An instance of an estimator or pipeline compatible with the scikit-learn API.
        An instance of this estimator is trained for each step. All of them 
        are stored in `self.estimators_`.
    estimators_ : dict
        Dictionary with estimators trained for each step. They are initialized 
        as a copy of `estimator`.
    steps : numpy array
        Future steps the forecaster will predict when using method `predict()`. 
        Since a different model is created for each step, this value should be 
        defined before training.
    max_step : int
        Maximum step the forecaster is able to predict. It is the maximum value
        included in `steps`.
    lags : numpy ndarray
        Lags used as predictors.
    lags_names : list
        Names of the lags used as predictors.
    max_lag : int
        Maximum lag included in `lags`.
    window_features : list
        Class or list of classes used to create window features.
    window_features_names : list
        Names of the window features to be included in the `X_train` matrix.
    window_features_class_names : list
        Names of the classes used to create the window features.
    max_size_window_features : int
        Maximum window size required by the window features.
    calendar_features : object
        Instance of `CalendarFeatures` used to create calendar features from the
        datetime index.
    calendar_features_names : list
        Names of the calendar features to extract, taken from the `features`
        attribute of the `calendar_features` object.
    window_size : int
        The window size needed to create the predictors. It is calculated as the 
        maximum value between `max_lag` and `max_size_window_features`. If 
        differentiation is used, `window_size` is increased by n units equal to 
        the order of differentiation so that predictors can be generated correctly.
    transformer_y : object transformer (preprocessor)
        An instance of a transformer (preprocessor) compatible with the scikit-learn
        preprocessing API with methods: fit, transform, fit_transform and inverse_transform.
        ColumnTransformers are not allowed since they do not have inverse_transform method.
        The transformation is applied to `y` before training the forecaster.
    transformer_exog : object transformer (preprocessor)
        An instance of a transformer (preprocessor) compatible with the scikit-learn
        preprocessing API. The transformation is applied to `exog` before training the
        forecaster. `inverse_transform` is not available when using ColumnTransformers.
    weight_func : Callable
        Function that defines the individual weights for each sample based on the
        index. For example, a function that assigns a lower weight to certain dates.
        Ignored if `estimator` does not have the argument `sample_weight` in its `fit`
        method. The resulting `sample_weight` cannot have negative values.
    source_code_weight_func : str
        Source code of the custom function used to create weights.
    differentiation : int
        Order of differencing applied to the time series before training the 
        forecaster.
    differentiation_max : int
        Maximum order of differentiation. For this Forecaster, it is equal to
        the value of the `differentiation` parameter.
    differentiator : TimeSeriesDifferentiator
        Skforecast object used to differentiate the time series.
    dropna_from_series : bool
        Determine whether NaN detected in the training matrices will be dropped.
    last_window_ : pandas DataFrame
        This window represents the most recent data observed by the predictor
        during its training phase. It contains the values needed to predict the
        next step immediately after the training data. These values are stored
        in the original scale of the time series before undergoing any transformations
        or differentiation. When `differentiation` parameter is specified, the
        dimensions of the `last_window_` are expanded as many values as the order
        of differentiation. For example, if `lags` = 7 and `differentiation` = 1,
        `last_window_` will have 8 values.
    index_type_ : type
        Type of index of the input used in training.
    index_freq_ : str
        Frequency of Index of the input used in training.
    training_range_ : pandas Index
        First and last values of index of the data used during training.
    series_name_in_ : str
        Name of the series provided by the user during training.
    exog_in_ : bool
        If the forecaster has been trained using exogenous variable/s.
    exog_names_in_ : list
        Names of the exogenous variables used during training.
    exog_type_in_ : type
        Type of exogenous data (pandas Series or DataFrame) used in training.
    exog_dtypes_in_ : dict
        Type of each exogenous variable/s used in training before the transformation
        applied by `transformer_exog`. If `transformer_exog` is not used, it
        is equal to `exog_dtypes_out_`.
    exog_dtypes_out_ : dict
        Type of each exogenous variable/s used in training after the transformation 
        applied by `transformer_exog`. If `transformer_exog` is not used, it 
        is equal to `exog_dtypes_in_`.
    X_train_window_features_names_out_ : list
        Names of the window features included in the matrix `X_train` created
        internally for training.
    X_train_calendar_features_names_out_ : list
        Names of the calendar features included in the matrix `X_train` created
        internally for training.
    X_train_exog_names_out_ : list
        Names of the exogenous variables included in the matrix `X_train` created
        internally for training. It can be different from `exog_names_in_` if
        some exogenous variables are transformed during the training process.
    X_train_direct_exog_names_out_ : list
        Same as `X_train_exog_names_out_` but using the direct format. The same 
        exogenous variable is repeated for each step.
    X_train_features_names_out_ : list
        Names of the features seen by each individual step estimator. These
        are the autoregressive features (lags + window features) and exogenous
        variable names.
    X_train_direct_features_names_out_ : list
        Names of all columns of the full training matrix created internally.
        Same as `X_train_features_names_out_` but with exogenous variables
        expanded with the `_step_N` suffix (direct format).
    categorical_features : str, list
        How categorical features are identified among the exogenous variables. It 
        can be 'auto', a list of column names or `None`.
    categorical_features_names_in_ : list
        Names of the exogenous variables considered as categorical.
    categorical_encoder : sklearn OrdinalEncoder
        `OrdinalEncoder` used internally to encode categorical features.
    fit_kwargs : dict
        Additional arguments to be passed to the `fit` method of the estimator.
    in_sample_residuals_ : numpy ndarray
        Residuals of the model when predicting training data. Only stored up to
        10_000 values. If `transformer_y` is not `None`, residuals are stored in
        the transformed scale. If `differentiation` is not `None`, residuals are
        stored after differentiation.
    in_sample_residuals_by_bin_ : dict
        In-sample residuals binned according to the predicted value each residual
        is associated with. The number of residuals stored per bin is limited to 
        `10_000 // self.binner.n_bins_` in the form `{bin: residuals}`. If 
        `transformer_y` is not `None`, residuals are stored in the transformed 
        scale. If `differentiation` is not `None`, residuals are stored after 
        differentiation. 
    out_sample_residuals_ : numpy ndarray
        Residuals of the model when predicting non-training data. Only stored up to
        10_000 values. Use `set_out_sample_residuals()` method to set values. If 
        `transformer_y` is not `None`, residuals are stored in the transformed 
        scale. If `differentiation` is not `None`, residuals are stored after 
        differentiation.
    out_sample_residuals_by_bin_ : dict
        Out of sample residuals binned according to the predicted value each residual
        is associated with. The number of residuals stored per bin is limited to 
        `10_000 // self.binner.n_bins_` in the form `{bin: residuals}`. If 
        `transformer_y` is not `None`, residuals are stored in the transformed 
        scale. If `differentiation` is not `None`, residuals are stored after 
        differentiation. 
    binner : skforecast.preprocessing.QuantileBinner
        `QuantileBinner` used to discretize residuals into k bins according 
        to the predicted values associated with each residual.
        Intervals used to discretize residuals into k bins according to the predicted
        values associated with each residual.
    binner_kwargs : dict
        Additional arguments to pass to the `QuantileBinner`.
    filter_train_X_y_index_cache_ : dict
        Cache storing column indices for each forecasting step to speed up the 
        creation of training matrices during backtesting. The cache uses step 
        numbers as keys and numpy arrays of column indices as values. This avoids 
        repeated calculations when filtering `X_train` for specific steps. The 
        cache is cleared during `fit()` and when `set_lags()` or 
        `set_window_features()` are called.
    filter_train_X_y_columns_cache_ : dict
        Cache storing column names for each forecasting step to speed up the 
        creation of training matrices during backtesting. The cache uses step 
        numbers as keys and lists of column names as values. This avoids repeated 
        string operations when removing step suffixes from column names. The cache 
        is cleared during `fit()` and when `set_lags()` or `set_window_features()` 
        are called.
    creation_date : str
        Date of creation.
    is_fitted : bool
        Tag to identify if the estimator has been fitted (trained).
    fit_date : str
        Date of last fit.
    skforecast_version : str
        Version of skforecast library used to create the forecaster.
    python_version : str
        Version of python used to create the forecaster.
    n_jobs : int
        The number of jobs to run in parallel, resolved from the argument
        `n_jobs`: a negative value with the rule of joblib
        (`cpu_count() + 1 + n_jobs`, at least 1) and 'auto' with the function
        skforecast.utils.select_n_jobs_fit_forecaster.
    forecaster_id : str, int
        Name used as an identifier of the forecaster.
    __skforecast_tags__ : dict
        Tags associated with the forecaster.
    _probabilistic_mode: str, bool
        Private attribute used to indicate whether the forecaster should perform 
        some calculations during backtesting.
    _allow_nan_predictions : bool
        Private attribute. If `True`, a linear model of scikit-learn returns NaN
        predictions when a predictor is NaN, instead of raising a `ValueError`.
        It is set to `True` only by `backtesting_forecaster`, in its copy of
        the forecaster, so that a missing value that only affects the steps of
        the `gap`, which are predicted and discarded, does not stop the
        backtesting; NaN predictions of scored dates raise before the metrics.

    Notes
    -----
    A separate model is created for each forecasting time step. It is important to
    note that all models share the same parameter and hyperparameter configuration.
     
    """

    def __init__(
        self,
        estimator: object,
        steps: int,
        lags: int | list[int] | np.ndarray | range | None = None,
        window_features: object | list[object] | None = None,
        calendar_features: object | None = None,
        transformer_y: object | None = None,
        transformer_exog: object | None = None,
        categorical_features: str | list[str] | None = 'auto',
        weight_func: Callable | None = None,
        differentiation: int | None = None,
        dropna_from_series: bool = False,
        fit_kwargs: dict[str, Any] | None = None,
        binner_kwargs: dict[str, Any] | None = None,
        n_jobs: int | str = 'auto',
        forecaster_id: str | int | None = None
    ) -> None:
        
        self.estimator                            = clone(estimator)
        self.calendar_features                    = (
            clone(calendar_features) if calendar_features is not None else None
        )
        self.calendar_features_names              = getattr(calendar_features, 'features', None)
        self.transformer_y                        = transformer_y
        self.transformer_exog                     = transformer_exog
        self.categorical_features                 = categorical_features
        self.weight_func                          = weight_func
        self.source_code_weight_func              = None
        self.differentiation                      = differentiation
        self.differentiation_max                  = None
        self.differentiator                       = None
        self.dropna_from_series                   = dropna_from_series
        self.last_window_                         = None
        self.index_type_                          = None
        self.index_freq_                          = None
        self.training_range_                      = None
        self.series_name_in_                      = None
        self.exog_in_                             = False
        self.exog_names_in_                       = None
        self.exog_type_in_                        = None
        self.exog_dtypes_in_                      = None
        self.exog_dtypes_out_                     = None
        self.categorical_features_names_in_       = None
        self.X_train_window_features_names_out_   = None
        self.X_train_calendar_features_names_out_ = None
        self.X_train_exog_names_out_              = None
        self.X_train_direct_exog_names_out_       = None
        self.X_train_features_names_out_          = None
        self.X_train_direct_features_names_out_   = None
        self.in_sample_residuals_                 = None
        self.out_sample_residuals_                = None
        self.in_sample_residuals_by_bin_          = None
        self.out_sample_residuals_by_bin_         = None
        self.filter_train_X_y_index_cache_        = {}
        self.filter_train_X_y_columns_cache_      = {}
        self.creation_date                        = pd.Timestamp.today().strftime('%Y-%m-%d %H:%M:%S')
        self.is_fitted                            = False
        self.fit_date                             = None
        self.skforecast_version                   = __version__
        self.python_version                       = sys.version.split(" ")[0]
        self.forecaster_id                        = forecaster_id
        self._probabilistic_mode                  = "binned"
        self._allow_nan_predictions               = False

        if not isinstance(steps, (int, np.integer)):
            raise TypeError(
                f"`steps` argument must be an int greater than or equal to 1. "
                f"Got {type(steps)}."
            )
        steps = int(steps)

        if steps < 1:
            raise ValueError(
                f"`steps` argument must be greater than or equal to 1. Got {steps}."
            )
        
        self.steps    = np.arange(steps) + 1
        self.max_step = steps

        self.estimators_ = {step: clone(self.estimator) for step in self.steps}
        self.lags, self.lags_names, self.max_lag = initialize_lags(type(self).__name__, lags)
        self.lags_are_contiguous = (
            self.lags is not None
            and np.array_equal(self.lags, np.arange(1, self.max_lag + 1))
        )
        self.window_features, self.window_features_names, self.max_size_window_features = (
            initialize_window_features(window_features)
        )
        if self.window_features is None and self.lags is None:
            raise ValueError(
                "At least one of the arguments `lags` or `window_features` "
                "must be different from None. This is required to create the "
                "predictors used in training the forecaster."
            )
        
        self.window_size = max(
            [ws for ws in [self.max_lag, self.max_size_window_features] 
             if ws is not None]
        )
        self.window_features_class_names = None
        if window_features is not None:
            self.window_features_class_names = [
                type(wf).__name__ for wf in self.window_features
            ]

        if categorical_features is not None:
            if not (
                (isinstance(categorical_features, str) and categorical_features == 'auto')
                or isinstance(categorical_features, list)
            ):
                raise ValueError(
                    f"Argument `categorical_features` must be `'auto'`, a list of "
                    f"column names, or `None`. Got {categorical_features}."
                )
            if isinstance(categorical_features, list):
                if len(categorical_features) == 0:
                    raise ValueError(
                        "Argument `categorical_features` must not be an empty list. "
                        "Use `None` to disable categorical encoding."
                    )

        self.categorical_encoder = OrdinalEncoder(
                                       dtype                 = float,
                                       handle_unknown        = 'use_encoded_value',
                                       unknown_value         = np.nan,
                                       encoded_missing_value = np.nan
                                   ).set_output(transform="pandas")

        self.weight_func, self.source_code_weight_func, _ = initialize_weights(
            forecaster_name = type(self).__name__, 
            estimator       = estimator, 
            weight_func     = weight_func, 
            series_weights  = None
        )

        if differentiation is not None:
            if not isinstance(differentiation, int) or differentiation < 1:
                raise ValueError(
                    f"Argument `differentiation` must be an integer equal to or "
                    f"greater than 1. Got {differentiation}."
                )
            self.differentiation = differentiation
            self.differentiation_max = differentiation
            self.window_size += differentiation
            self.differentiator = TimeSeriesDifferentiator(
                order=differentiation, window_size=self.window_size
            )

        self.fit_kwargs = check_select_fit_kwargs(
                              estimator  = estimator,
                              fit_kwargs = fit_kwargs
                          )
        
        self.binner_kwargs = binner_kwargs
        if binner_kwargs is None:
            self.binner_kwargs = {
                'n_bins': 10, 'method': 'linear', 'subsample': 200000,
                'random_state': 789654, 'dtype': np.float64
            }
        self.binner = QuantileBinner(**self.binner_kwargs)
        self.binner_intervals_ = None

        if n_jobs == 'auto':
            self.n_jobs = select_n_jobs_fit_forecaster(
                              forecaster_name = type(self).__name__,
                              estimator       = self.estimator
                          )
        else:
            self.n_jobs = _resolve_n_jobs(n_jobs)
        
        self.__skforecast_tags__ = {
            "library": "skforecast",
            "forecaster_name": "ForecasterDirect",
            "forecaster_task": "regression",
            "forecasting_scope": "single-series",  # single-series | global
            "forecasting_strategy": "direct",   # recursive | direct | deep_learning | foundation
            "multiple_estimators": False,
            "index_types_supported": ["pandas.RangeIndex", "pandas.DatetimeIndex"],
            "requires_index_frequency": True,

            "allowed_input_types_series": ["pandas.Series"],
            "supports_exog": True,
            "allowed_input_types_exog": ["pandas.Series", "pandas.DataFrame"],
            "handles_missing_values_series": True, 
            "handles_missing_values_exog": True, 

            "supports_lags": True,
            "supports_window_features": True,
            "supports_calendar_features": True,
            "supports_transformer_series": True,
            "supports_transformer_exog": True,
            "supports_categorical_features": True,
            "supports_weight_func": True,
            "supports_differentiation": True,

            "prediction_types": ["point", "interval", "bootstrapping", "quantiles", "distribution"],
            "supports_probabilistic": True,
            "probabilistic_methods": ["bootstrapping", "conformal"],
            "handles_binned_residuals": True
        }

    def __repr__(
        self
    ) -> str:
        """
        Information displayed when a ForecasterDirect object is printed.
        """

        (
            params,
            _,
            _,
            exog_names_in_,
            _,
        ) = self._preprocess_repr(
                estimator      = self.estimator,
                exog_names_in_ = self.exog_names_in_
            )
        
        params = self._format_text_repr(params)
        exog_names_in_ = self._format_text_repr(exog_names_in_)

        info = (
            f"{'=' * len(type(self).__name__)} \n"
            f"{type(self).__name__} \n"
            f"{'=' * len(type(self).__name__)} \n"
            f"Estimator: {type(self.estimator).__name__} \n"
            f"Lags: {self.lags} \n"
            f"Window features: {self.window_features_names} \n"
            f"Calendar features: {self.calendar_features_names} \n"
            f"Window size: {self.window_size} \n"
            f"Maximum steps to predict: {self.max_step} \n"
            f"Series name: {self.series_name_in_} \n"
            f"Exogenous included: {self.exog_in_} \n"
            f"Exogenous names: {exog_names_in_} \n"
            f"Categorical features: {self.categorical_features} \n"
            f"Transformer for y: {self.transformer_y} \n"
            f"Transformer for exog: {self.transformer_exog} \n"
            f"Weight function included: {True if self.weight_func is not None else False} \n"
            f"Differentiation order: {self.differentiation} \n"
            f"Drop NaN from series: {self.dropna_from_series} \n"
            f"Training range: {self.training_range_.to_list() if self.is_fitted else None} \n"
            f"Training index type: {str(self.index_type_).split('.')[-1][:-2] if self.is_fitted else None} \n"
            f"Training index frequency: {self.index_freq_ if self.is_fitted else None} \n"
            f"Estimator parameters: {params} \n"
            f"fit_kwargs: {self.fit_kwargs} \n"
            f"Creation date: {self.creation_date} \n"
            f"Last fit date: {self.fit_date} \n"
            f"Skforecast version: {self.skforecast_version} \n"
            f"Python version: {self.python_version} \n"
            f"Forecaster id: {self.forecaster_id} \n"
        )

        return _escape_control_chars(info)

    def _repr_html_(self) -> str:
        """
        HTML representation of the object.
        The "General Information" section is expanded by default.
        """

        (
            params,
            _,
            _,
            exog_names_in_,
            _,
        ) = self._preprocess_repr(
                estimator                       = self.estimator,
                exog_names_in_                  = self.exog_names_in_,
                categorical_features_names_in_  = self.categorical_features_names_in_,
                as_html                         = True,
            )

        style, unique_id = get_style_repr_html(self.is_fitted)

        content = f"""
        <div class="container-{unique_id}">
            <p style="font-size: 1.5em; font-weight: bold; margin-block-start: 0.83em; margin-block-end: 0.83em;">{type(self).__name__}</p>
            <details open>
                <summary>General Information</summary>
                <ul>
                    <li><strong>Estimator:</strong> {_escape_html(type(self.estimator).__name__)}</li>
                    <li><strong>Lags:</strong> {_escape_html(self.lags)}</li>
                    <li><strong>Window features:</strong> {_escape_html(self.window_features_names)}</li>
                    <li><strong>Calendar features:</strong> {_escape_html(self.calendar_features_names)}</li>
                    <li><strong>Window size:</strong> {_escape_html(self.window_size)}</li>
                    <li><strong>Maximum steps to predict:</strong> {_escape_html(self.max_step)}</li>
                    <li><strong>Series name:</strong> {_escape_html(self.series_name_in_)}</li>
                    <li><strong>Exogenous included:</strong> {_escape_html(self.exog_in_)}</li>
                    <li><strong>Categorical features:</strong> {_escape_html(self.categorical_features)}</li>
                    <li><strong>Weight function included:</strong> {_escape_html(self.weight_func is not None)}</li>
                    <li><strong>Differentiation order:</strong> {_escape_html(self.differentiation)}</li>
                    <li><strong>Drop NaN from series:</strong> {_escape_html(self.dropna_from_series)}</li>
                    <li><strong>Creation date:</strong> {_escape_html(self.creation_date)}</li>
                    <li><strong>Last fit date:</strong> {_escape_html(self.fit_date)}</li>
                    <li><strong>Skforecast version:</strong> {_escape_html(self.skforecast_version)}</li>
                    <li><strong>Python version:</strong> {_escape_html(self.python_version)}</li>
                    <li><strong>Forecaster id:</strong> {_escape_html(self.forecaster_id)}</li>
                </ul>
            </details>
            <details>
                <summary>Exogenous Variables</summary>
                <p style="margin: 0.2em 0 0.2em 1.5em;">{exog_names_in_}</p>
            </details>
            <details>
                <summary>Data Transformations</summary>
                <ul>
                    <li><strong>Transformer for y:</strong> {_escape_html(self.transformer_y)}</li>
                    <li><strong>Transformer for exog:</strong> {_escape_html(self.transformer_exog)}</li>
                </ul>
            </details>
            <details>
                <summary>Training Information</summary>
                <ul>
                    <li><strong>Training range:</strong> {_escape_html(self.training_range_.to_list() if self.is_fitted else 'Not fitted')}</li>
                    <li><strong>Training index type:</strong> {_escape_html(str(self.index_type_).split('.')[-1][:-2] if self.is_fitted else 'Not fitted')}</li>
                    <li><strong>Training index frequency:</strong> {_escape_html(self.index_freq_.freqstr if hasattr(self.index_freq_, 'freqstr') else str(self.index_freq_) if self.is_fitted else 'Not fitted')}</li>
                </ul>
            </details>
            <details>
                <summary>Estimator Parameters</summary>
                <ul>
                    {params}
                </ul>
            </details>
            <details>
                <summary>Fit Kwargs</summary>
                <ul>
                    {_escape_html(self.fit_kwargs)}
                </ul>
            </details>
            <p>
                <a href="https://skforecast.org/{__version__}/api/forecasterdirect.html">&#128214; <strong>API Reference</strong></a>
                &nbsp;&nbsp;
                <a href="https://skforecast.org/{__version__}/user_guides/direct-multi-step-forecasting.html">&#128221; <strong>User Guide</strong></a>
            </p>
        </div>
        """

        # Return the combined style and content
        return style + content

    def _create_lags(
        self,
        y: np.ndarray,
        X_as_pandas: bool = False,
        train_index: pd.Index | None = None
    ) -> tuple[np.ndarray | pd.DataFrame | None, np.ndarray]:
        """
        Create the lagged values and their target variable from a time series.
        
        Note that the returned matrix `X_data` contains the lag 1 in the first 
        column, the lag 2 in the second column and so on.

        Parameters
        ----------
        y : numpy ndarray
            Training time series values.
        X_as_pandas : bool, default False
            If `True`, the returned matrix `X_data` is a pandas DataFrame.
        train_index : pandas Index, default None
            Index of the training data. It is used to create the pandas DataFrame
            `X_data` when `X_as_pandas` is `True`.

        Returns
        -------
        X_data : numpy ndarray, pandas DataFrame, None
            Lagged values (predictors).
        y_data : numpy ndarray
            Values of the time series related to each row of `X_data`.

        Notes
        -----
        Returned matrices may be views into the original `y` so care must be taken
        when modifying them.

        """

        windows = np.lib.stride_tricks.sliding_window_view(y, self.window_size + self.max_step)

        X_data = None
        if self.lags is not None:
            if self.lags_are_contiguous:
                # Basic slice → view (no copy); reversed to put lag_1 first.
                X_data = windows[:, self.window_size - self.max_lag:self.window_size][:, ::-1]
            else:
                # Non-contiguous lags require fancy indexing, which forces a copy.
                lag_indices = [self.window_size - lag for lag in self.lags]
                X_data = windows[:, lag_indices]

            if X_as_pandas:
                X_data = pd.DataFrame(
                             data    = X_data,
                             columns = self.lags_names,
                             index   = train_index
                         )

        y_data = windows[:, self.window_size : self.window_size + self.max_step]

        return X_data, y_data

    def _create_window_features(
        self, 
        y: pd.Series,
        train_index: pd.Index,
        X_as_pandas: bool = False,
    ) -> tuple[list[np.ndarray | pd.DataFrame], list[str]]:
        """
        Create window features from a time series.
        
        Parameters
        ----------
        y : pandas Series
            Training time series.
        train_index : pandas Index
            Index of the training data. It is used to create the pandas DataFrame
            `X_train_window_features` when `X_as_pandas` is `True`.
        X_as_pandas : bool, default False
            If `True`, the returned matrix `X_train_window_features` is a 
            pandas DataFrame.

        Returns
        -------
        X_train_window_features : list
            List of numpy ndarrays or pandas DataFrames with the window features.
        X_train_window_features_names_out_ : list
            Names of the window features.
        
        """

        len_train_index = len(train_index)
        X_train_window_features = []
        X_train_window_features_names_out_ = []
        for wf in self.window_features:
            X_train_wf = wf.transform_batch(y)
            if not isinstance(X_train_wf, pd.DataFrame):
                raise TypeError(
                    f"The method `transform_batch` of {type(wf).__name__} "
                    f"must return a pandas DataFrame."
                )
            X_train_wf = X_train_wf.iloc[-len_train_index:]
            if not len(X_train_wf) == len_train_index:
                raise ValueError(
                    f"The method `transform_batch` of {type(wf).__name__} "
                    f"must return a DataFrame with the same number of rows as "
                    f"the input time series - (`window_size` + (`steps` - 1)): {len_train_index}."
                )
            X_train_wf.index = train_index
            
            X_train_window_features_names_out_.extend(X_train_wf.columns)
            if not X_as_pandas:
                X_train_wf = X_train_wf.to_numpy()     
            X_train_window_features.append(X_train_wf)

        return X_train_window_features, X_train_window_features_names_out_

    def _create_train_X_y(
        self,
        y: pd.Series,
        exog: pd.Series | pd.DataFrame | None = None
    ) -> tuple[
        np.ndarray,
        np.ndarray | None,
        np.ndarray | None,
        dict[int, np.ndarray], 
        dict[int, pd.Index],
        list[str], 
        list[str],
        list[str], 
        list[str], 
        list[str], 
        dict[str, type], 
        dict[str, type]
    ]:
        """
        Create training matrices from univariate time series and exogenous
        variables. The resulting matrices contain the target variable and 
        predictors needed to train all the estimators (one per step).
        
        Parameters
        ----------
        y : pandas Series
            Training time series.
        exog : pandas Series, pandas DataFrame, default None
            Exogenous variable/s included as predictor/s. Must have the same
            number of observations as `y` and their indexes must be aligned.

        Returns
        -------
        X_train_autoreg : numpy ndarray
            Autoregressive training values (lags + window features) for each
            step, shape (n_train, n_autoreg).
        X_train_exog : numpy ndarray, None
            Processed exogenous variables without direct expansion, shape
            (n_train + max_step - 1, exog_cols). `None` if no exogenous
            variables are used.
        X_train_calendar : numpy ndarray, None
            Calendar features without direct expansion, shape
            (n_train + max_step - 1, calendar_cols). `None` if no calendar
            features are used.
        y_train : dict
            Values of the time series related to each row of `X_train_autoreg`
            for each step in the form {step: y_step_[i]}.
        train_index : dict
            Indexes of the time series for each step in the form {step: train_index_step_[i]}.
        exog_names_in_ : list
            Names of the exogenous variables used during training.
        categorical_features_names_in_ : list
            Names of the exogenous variables considered as categorical.
        X_train_exog_names_out_ : list
            Names of the exogenous variables included in the matrix `X_train` created
            internally for training. It can be different from `exog_names_in_` if
            some exogenous variables are transformed during the training process.
        X_train_features_names_out_ : list
            Names of the features seen by each individual step estimator
            (autoregressive + exogenous names).
        X_train_direct_features_names_out_ : list
            Names of all columns of the full training matrix (autoregressive +
            exogenous expanded with the `_step_N` suffix).
        exog_dtypes_in_ : dict
            Type of each exogenous variable/s used in training before the transformation
            applied by `transformer_exog`. If `transformer_exog` is not used, it
            is equal to `exog_dtypes_out_`.
        exog_dtypes_out_ : dict
            Type of each exogenous variable/s used in training after the transformation 
            applied by `transformer_exog`. If `transformer_exog` is not used, it 
            is equal to `exog_dtypes_in_`.

        Notes
        -----
        If `y` or `exog` contain interspersed NaN values, rows where `y_train`
        is NaN are always removed per step. Rows where `X_train` contains NaN
        (from lagged NaN in `y` or from NaN in `exog`) are removed only if
        `dropna_from_series=True`; otherwise a warning is issued. Because each
        step has its own target, NaN filtering is applied per step during
        fitting rather than globally.
        
        """

        check_y(y=y, allow_nan=True)
        y = input_to_frame(data=y, input_name='y')

        if len(y) < self.window_size + self.max_step:
            raise ValueError(
                f"Minimum length of `y` for training this forecaster is "
                f"{self.window_size + self.max_step}. Reduce the number of "
                f"predicted steps, {self.max_step}, or the maximum "
                f"window_size, {self.window_size}, if no more data is available.\n"
                f"    Length `y`: {len(y)}.\n"
                f"    Max step : {self.max_step}.\n"
                f"    Max window size: {self.window_size}.\n"
                f"    Lags window size: {self.max_lag}.\n"
                f"    Window features window size: {self.max_size_window_features}."
            )

        fit_transformer = False if self.is_fitted else True
        y = transform_dataframe(
                df                  = y, 
                transformer         = self.transformer_y,
                fit                 = fit_transformer,
                inverse_transform   = False,
                force_single_column = True
            )
        
        y_values, y_index = check_extract_values_and_index(data=y, data_label='`y`')

        if self.calendar_features is not None:
            if not isinstance(y_index, pd.DatetimeIndex):
                raise TypeError(
                    "When `calendar_features` is not `None`, the index of `y` must "
                    "be a pandas DatetimeIndex."
                )

        if self.differentiation is not None:
            if not self.is_fitted:
                y_values = self.differentiator.fit_transform(y_values)
            else:
                differentiator = copy(self.differentiator)
                y_values = differentiator.fit_transform(y_values)

        exog_names_in_ = None
        exog_dtypes_in_ = None
        exog_dtypes_out_ = None
        X_train_exog_names_out_ = None
        categorical_features_names_in_ = None
        if exog is not None:
            check_exog(exog=exog, allow_nan=True)
            exog = input_to_frame(data=exog, input_name='exog')
            _, exog_index = check_extract_values_and_index(
                data=exog, data_label='`exog`', ignore_freq=True, return_values=False
            )

            y_index_no_ws = y_index[self.window_size:]
            len_y = len(y_values)
            len_y_no_ws = len_y - self.window_size
            len_exog = len(exog)
            if not len_exog == len_y and not len_exog == len_y_no_ws:
                raise ValueError(
                    f"Length of `exog` must be equal to the length of `y` (if index is "
                    f"fully aligned) or length of `y` - `window_size` (if `exog` "
                    f"starts after the first `window_size` values).\n"
                    f"    `exog`              : ({exog_index[0]} -- {exog_index[-1]})  (n={len_exog})\n"
                    f"    `y`                 : ({y.index[0]} -- {y.index[-1]})  (n={len_y})\n"
                    f"    `y` - `window_size` : ({y_index_no_ws[0]} -- {y_index_no_ws[-1]})  (n={len_y_no_ws})"
                )

            # NOTE: Need here for filter_train_X_y_for_step to work without fitting
            self.exog_in_ = True
            exog_names_in_ = exog.columns.to_list()
            exog_dtypes_in_ = get_exog_dtypes(exog=exog)

            exog = transform_dataframe(
                       df                = exog,
                       transformer       = self.transformer_exog,
                       fit               = fit_transformer,
                       inverse_transform = False
                   )

            if self.categorical_features is not None:
                if self.categorical_features == 'auto':
                    categorical_features_names_in_ = [
                        col for col, dtype in exog.dtypes.items()
                        if not pd.api.types.is_numeric_dtype(dtype)
                        and not pd.api.types.is_bool_dtype(dtype)
                    ]
                else:
                    missing_cols = set(self.categorical_features) - set(exog.columns)
                    if missing_cols:
                        raise ValueError(
                            f"The following columns specified in `categorical_features` "
                            f"are not present in `exog` after `transformer_exog`: "
                            f"{missing_cols}."
                        )
                    categorical_features_names_in_ = list(self.categorical_features)

                if categorical_features_names_in_:
                    # NOTE: Without `transformer_exog`, `exog` can be the user's
                    # object. A shallow copy protects it: assigning the encoded columns
                    # replaces them, it never writes into the user's arrays.
                    if self.transformer_exog is None:
                        exog = exog.copy(deep=False)
                    if fit_transformer:
                        exog[categorical_features_names_in_] = (
                            self.categorical_encoder.fit_transform(
                                exog[categorical_features_names_in_]
                            )
                        )
                    else:
                        exog[categorical_features_names_in_] = (
                            self.categorical_encoder.transform(
                                exog[categorical_features_names_in_]
                            )
                        )

            if self.categorical_features is None:
                check_exog_dtypes(exog, call_check_exog=False)

            X_train_exog_names_out_ = exog.columns.to_list()
            exog_dtypes_out_ = get_exog_dtypes(exog=exog)

            exog = _exog_to_numpy(exog)

            if len_exog == len_y:
                if not exog_index.equals(y_index):
                    raise ValueError(
                        "When `exog` has the same length as `y`, the index of "
                        "`exog` must be aligned with the index of `y` "
                        "to ensure the correct alignment of values."
                    )
                # The first `self.window_size` positions have to be removed from 
                # exog since they are not in X_train.
                exog = exog[self.window_size:, ]
            else:
                if not exog_index.equals(y_index_no_ws):
                    raise ValueError(
                        "When `exog` doesn't contain the first `window_size` observations, "
                        "the index of `exog` must be aligned with the index of `y` minus "
                        "the first `window_size` observations to ensure the correct "
                        "alignment of values."
                    )
        
        X_train_autoreg = []
        X_train_features_names_out_ = []
        X_train_direct_features_names_out_ = []
        train_index = y_index[self.window_size + (self.max_step - 1):]
        len_train_index = len(train_index)

        X_train_lags, y_train = self._create_lags(
            y=y_values, train_index=train_index
        )
        if X_train_lags is not None:
            X_train_autoreg.append(X_train_lags)
            X_train_features_names_out_.extend(self.lags_names)
            X_train_direct_features_names_out_.extend(self.lags_names)
        
        X_train_window_features_names_out_ = None
        if self.window_features is not None:
            n_diff = 0 if self.differentiation is None else self.differentiation
            end_wf = None if self.max_step == 1 else -(self.max_step - 1)
            y_window_features = pd.Series(
                y_values[n_diff:end_wf], index=y_index[n_diff:end_wf]
            )
            X_train_window_features, X_train_window_features_names_out_ = (
                self._create_window_features(
                    y=y_window_features, train_index=train_index
                )
            )
            X_train_autoreg.extend(X_train_window_features)
            X_train_features_names_out_.extend(X_train_window_features_names_out_)
            X_train_direct_features_names_out_.extend(X_train_window_features_names_out_)

        # NOTE: Need here for filter_train_X_y_for_step to work without fitting
        self.X_train_window_features_names_out_ = X_train_window_features_names_out_
        
        if len(X_train_autoreg) == 1:
            X_train_autoreg = X_train_autoreg[0]
        else:
            X_train_autoreg = np.concatenate(X_train_autoreg, axis=1)

        X_train_exog = None
        if exog is not None:
            # NOTE: exog is kept without direct expansion to save memory.
            # Each step slices its corresponding rows in _create_train_X_y_step.
            X_train_exog = exog

            X_train_direct_exog_names_out_ = [
                f"{col}_step_{i + 1}"
                for i in range(self.max_step)
                for col in X_train_exog_names_out_
            ]

            # NOTE: Need here for filter_train_X_y_for_step to work without fitting
            self.X_train_direct_exog_names_out_ = X_train_direct_exog_names_out_

            X_train_features_names_out_.extend(X_train_exog_names_out_)
            X_train_direct_features_names_out_.extend(X_train_direct_exog_names_out_)

        X_train_calendar = None
        if self.calendar_features is not None:
            # NOTE: Calendar features are kept without direct expansion to save
            # memory. Each step slices its corresponding rows in
            # _create_train_X_y_step. They are computed on the index aligned
            # with `X_train_exog` (`y_index` without the first `window_size`
            # observations).
            calendar_index = y_index[self.window_size:]
            X_train_calendar = (
                self.calendar_features.fit_transform(calendar_index).to_numpy()
            )
            X_train_calendar_features_names_out_ = (
                self.calendar_features.feature_names_out_
            )
            X_train_direct_calendar_names_out_ = [
                f"{col}_step_{i + 1}"
                for i in range(self.max_step)
                for col in X_train_calendar_features_names_out_
            ]

            # NOTE: Need here for filter_train_X_y_for_step to work without fitting
            self.X_train_calendar_features_names_out_ = X_train_calendar_features_names_out_

            X_train_features_names_out_.extend(X_train_calendar_features_names_out_)
            X_train_direct_features_names_out_.extend(X_train_direct_calendar_names_out_)

        if len(X_train_features_names_out_) != len(set(X_train_features_names_out_)):
            duplicated_names = [
                name for name in set(X_train_features_names_out_)
                if X_train_features_names_out_.count(name) > 1
            ]
            raise ValueError(
                f"Duplicated feature names detected in X_train: {duplicated_names}."
            )

        # NOTE: With only lags (or only window features), `X_train_autoreg` is a
        # view of `sliding_window_view` that is neither C nor F contiguous. Some
        # linear models copy it again in every product with `X`. Without exog or
        # calendar features every step uses `X_train_autoreg` as it is, so one
        # copy here serves all the steps (with them, each step is built with
        # `np.concatenate`, which is already C-contiguous).
        if (
            X_train_exog is None
            and X_train_calendar is None
            and _prefers_c_contiguous_X(self.estimator)
        ):
            X_train_autoreg = np.ascontiguousarray(X_train_autoreg)

        # NOTE: NaN rows are counted per step here, without building the
        # training matrix of each step, and dropped in the `_filter_nan_X_y_step`
        # method during the training of each step. Rows with a NaN target are
        # always dropped; rows with NaN predictors (and a non-NaN target) only
        # if `dropna_from_series` is `True`.
        _warn_nan_training_rows_direct(
            y_train            = y_train,
            X_train_autoreg    = X_train_autoreg,
            X_train_exog       = X_train_exog,
            steps              = self.steps,
            dropna_from_series = self.dropna_from_series,
            series_name        = "`y`"
        )

        y_train = {
            step: y_train[:, step - 1] for step in self.steps
        }

        train_index = {
            step: y_index[self.window_size + step - 1:][:len_train_index]
            for step in self.steps
        }

        return (
            X_train_autoreg,
            X_train_exog,
            X_train_calendar,
            y_train,
            train_index,
            exog_names_in_,
            categorical_features_names_in_,
            X_train_exog_names_out_,
            X_train_features_names_out_,
            X_train_direct_features_names_out_,
            exog_dtypes_in_,
            exog_dtypes_out_
        )

    def _create_train_X_y_step(
        self,
        X_train_autoreg: np.ndarray,
        X_train_exog: np.ndarray | None,
        X_train_calendar: np.ndarray | None,
        y_train: dict,
        step: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Create the training matrix and target for a specific step by
        concatenating the autoregressive features with the exogenous and
        calendar slices aligned to that step. This avoids expanding the
        full exog/calendar into a direct matrix of shape (n, cols * steps).

        Parameters
        ----------
        X_train_autoreg : numpy ndarray
            Autoregressive features (lags + window features), shape
            (n_train, n_autoreg).
        X_train_exog : numpy ndarray, None
            Processed exogenous variables without direct expansion, shape
            (n_train + max_step - 1, exog_cols). `None` if no exogenous
            variables are used.
        X_train_calendar : numpy ndarray, None
            Calendar features without direct expansion, shape
            (n_train + max_step - 1, calendar_cols). `None` if no calendar
            features are used.
        y_train : dict
            Target values per step in the form {step: array(n_train,)}.
        step : int
            Step number (1-based).

        Returns
        -------
        X_train_step : numpy ndarray
            Training matrix for the step, shape
            (n_train, n_autoreg + exog_cols + calendar_cols).
        y_train_step : numpy ndarray
            Target values for the step, shape (n_train,).

        """

        y_train_step = y_train[step]

        if X_train_exog is None and X_train_calendar is None:
            # NOTE: All steps share the same X_train_autoreg array. Callers
            # must not modify it in-place to avoid corrupting other steps.
            return X_train_autoreg, y_train_step
        
        n_train = X_train_autoreg.shape[0]
        X_train_step = [X_train_autoreg]
        if X_train_exog is not None:
            X_train_step.append(X_train_exog[step - 1 : step - 1 + n_train, :])
        if X_train_calendar is not None:
            X_train_step.append(X_train_calendar[step - 1 : step - 1 + n_train, :])
        
        X_train_step = np.concatenate(X_train_step, axis=1)

        return X_train_step, y_train_step

    def _filter_nan_X_y_step(
        self,
        X_train_step: np.ndarray,
        y_train_step: np.ndarray,
        train_index_step: pd.Index | None = None
    ) -> tuple[np.ndarray, np.ndarray, pd.Index | None]:
        """
        Remove rows with NaN from the training data for a single step.

        Rows where `y_train_step` contains NaN are always removed. Rows where
        `X_train_step` contains NaN are removed only when `self.dropna_from_series` 
        is `True`.

        Parameters
        ----------
        X_train_step : numpy ndarray
            Training matrix for the step, shape (n_train, n_features).
        y_train_step : numpy ndarray
            Target values for the step, shape (n_train,).
        train_index_step : pandas Index, default None
            Index associated with the training data for the step. If `None`,
            no index filtering is performed.

        Returns
        -------
        X_train_step : numpy ndarray
            Filtered training matrix.
        y_train_step : numpy ndarray
            Filtered target values.
        train_index_step : pandas Index, None
            Filtered index. `None` if no index was provided.

        """

        if np.isnan(y_train_step).any():
            mask = ~np.isnan(y_train_step)
            y_train_step = y_train_step[mask]
            X_train_step = X_train_step[mask]
            if train_index_step is not None:
                train_index_step = train_index_step[mask]

        if self.dropna_from_series:
            nan_rows = pd.isna(X_train_step).any(axis=1)
            if nan_rows.any():
                mask = ~nan_rows
                X_train_step = X_train_step[mask]
                y_train_step = y_train_step[mask]
                if train_index_step is not None:
                    train_index_step = train_index_step[mask]

        if len(y_train_step) == 0:
            raise ValueError(
                _all_samples_removed_message(
                    series_name              = "`y`",
                    dropna_from_series       = self.dropna_from_series,
                    max_lag                  = self.max_lag,
                    max_size_window_features = self.max_size_window_features,
                    estimator                = self.estimator
                )
            )

        return X_train_step, y_train_step, train_index_step

    @manage_warnings
    def create_train_X_y(
        self,
        y: pd.Series,
        exog: pd.Series | pd.DataFrame | None = None,
        suppress_warnings: bool = False
    ) -> tuple[pd.DataFrame, dict[int, pd.Series]]:
        """
        Create training matrices from univariate time series and exogenous
        variables. The resulting matrices contain the target variable and 
        predictors needed to train all the estimators (one per step).
        
        Parameters
        ----------
        y : pandas Series
            Training time series.
        exog : pandas Series, pandas DataFrame, default None
            Exogenous variable/s included as predictor/s. Must have the same
            number of observations as `y` and their indexes must be aligned.
        suppress_warnings : bool, default False
            If `True`, skforecast warnings will be suppressed during the creation
            of the training matrices. See skforecast.exceptions.warn_skforecast_categories 
            for more information.

        Returns
        -------
        X_train : pandas DataFrame
            Training values (predictors) for each step. Note that the index 
            corresponds to that of the last step. It is updated for the corresponding 
            step in the `filter_train_X_y_for_step` method.
        y_train : dict
            Values of the time series related to each row of `X_train` for each 
            step in the form {step: y_step_[i]}.

        Notes
        -----
        If `y` or `exog` contain interspersed NaN values, rows where `y_train`
        is NaN are always removed per step. Rows where `X_train` contains NaN
        (from lagged NaN in `y` or from NaN in `exog`) are removed only if
        `dropna_from_series=True`; otherwise a warning is issued. Because each
        step has its own target, NaN filtering is applied per step during
        fitting rather than globally.
        
        """

        (
            X_train_autoreg,
            X_train_exog,
            X_train_calendar,
            y_train,
            train_index,
            _,
            _,
            _,
            _,
            X_train_direct_features_names_out_,
            _,
            exog_dtypes_out_
        ) = self._create_train_X_y(y=y, exog=exog)

        X_train = [X_train_autoreg]
        if X_train_exog is not None:
            exog_direct, _ = exog_to_direct_numpy(
                exog=X_train_exog, steps=self.max_step
            )
            X_train.append(exog_direct)
        if X_train_calendar is not None:
            calendar_direct, _ = exog_to_direct_numpy(
                exog=X_train_calendar, steps=self.max_step
            )
            X_train.append(calendar_direct)

        if len(X_train) == 1:
            X_train = X_train[0]
        else:
            X_train = np.concatenate(X_train, axis=1)

        # NOTE: pandas 3 copies a numpy array passed to the constructor unless
        # `copy=False`. A writeable `X_train` is a new array in pandas 3, so
        # the copy is not needed. A read-only `X_train` is a view (with only
        # lags, of the internal copy of `y`; with only window features, of
        # their output) and keeps the default of each pandas version: pandas 2
        # does not copy it, pandas 3 does.
        X_train = pd.DataFrame(
                      data    = X_train,
                      index   = train_index[self.max_step],
                      columns = X_train_direct_features_names_out_,
                      copy    = False if X_train.flags.writeable else None
                  )
        
        if exog_dtypes_out_ is not None:
            X_train_dtypes = {col: float for col in X_train_direct_features_names_out_}
            exog_dtypes_direct = {
                f"{col}_step_{i + 1}": dtype
                for col, dtype in exog_dtypes_out_.items()
                for i in range(self.max_step)
            }
            X_train_dtypes.update(exog_dtypes_direct)
            X_train = compat.astype(X_train, X_train_dtypes, changed_only=True)

        y_train = {
            step: pd.Series(
                      data  = y_train[step],
                      index = train_index[step],
                      name  = f"y_step_{step}"
                  )
            for step in self.steps
        }

        return X_train, y_train

    def filter_train_X_y_for_step(
        self,
        step: int,
        X_train: pd.DataFrame,
        y_train: dict[int, pd.Series],
        remove_suffix: bool = False
    ) -> tuple[pd.DataFrame, pd.Series]:
        """
        Select the columns needed to train a forecaster for a specific step.  
        The input matrices should be created using `create_train_X_y` method. 
        This method updates the index of `X_train` to the corresponding one 
        according to `y_train`. If `remove_suffix=True` the suffix "_step_i" 
        will be removed from the column names.

        Parameters
        ----------
        step : int
            Step for which columns must be selected. Starts at 1.
        X_train : pandas DataFrame
            Training data created with `create_train_X_y`.
        y_train : dict
            Dict created with `create_train_X_y`.
        remove_suffix : bool, default False
            If True, suffix "_step_i" is removed from the column names.

        Returns
        -------
        X_train_step : pandas DataFrame
            Training values (predictors) for the selected step.
        y_train_step : pandas Series
            Values of the time series related to each row of `X_train`.

        """

        if (step < 1) or (step > self.max_step):
            raise ValueError(
                f"Invalid value `step`. For this forecaster, minimum value is 1 "
                f"and the maximum step is {self.max_step}."
            )

        y_train_step = y_train[step]

        has_exog = self.exog_in_
        has_calendar = self.calendar_features is not None
        if not has_exog and not has_calendar:
            X_train_step = X_train
        else:
            if step not in self.filter_train_X_y_index_cache_:

                n_lags = len(self.lags) if self.lags is not None else 0
                n_window_features = (
                    len(self.X_train_window_features_names_out_) if self.window_features is not None else 0
                )
                n_autoreg = n_lags + n_window_features
                idx_columns = [np.arange(n_autoreg)]
                offset = n_autoreg

                if has_exog:
                    n_exog = len(self.X_train_direct_exog_names_out_) // self.max_step
                    idx_columns.append(
                        np.arange(
                            offset + (step - 1) * n_exog, 
                            offset + step * n_exog
                        )
                    )
                    offset += n_exog * self.max_step
                
                if has_calendar:
                    n_calendar = len(self.X_train_calendar_features_names_out_)
                    idx_columns.append(
                        np.arange(
                            offset + (step - 1) * n_calendar,
                            offset + step * n_calendar
                        )
                    )
                    offset += n_calendar * self.max_step
                
                idx_columns = np.concatenate(idx_columns)
                self.filter_train_X_y_index_cache_[step] = idx_columns

            idx_columns = self.filter_train_X_y_index_cache_[step]
            X_train_step = X_train.iloc[:, idx_columns]

        X_train_step.index = y_train_step.index

        if remove_suffix:
            if step not in self.filter_train_X_y_columns_cache_:
                new_columns = [
                    col_name.replace(f"_step_{step}", "")
                    for col_name in X_train_step.columns
                ]
                self.filter_train_X_y_columns_cache_[step] = new_columns
            
            X_train_step.columns = self.filter_train_X_y_columns_cache_[step]
            y_train_step.name = y_train_step.name.replace(f"_step_{step}", "")

        # NaN filtering: same logic as _filter_nan_X_y_step but on pandas
        nan_y = y_train_step.isna()
        if nan_y.any():
            y_train_step = y_train_step[~nan_y]
            X_train_step = X_train_step[~nan_y]

        if self.dropna_from_series:
            nan_X = X_train_step.isna().any(axis=1)
            if nan_X.any():
                X_train_step = X_train_step[~nan_X]
                y_train_step = y_train_step[~nan_X]

        return X_train_step, y_train_step

    def _train_test_split_one_step_ahead(
        self,
        y: pd.Series,
        initial_train_size: int,
        exog: pd.Series | pd.DataFrame | None = None
    ) -> tuple[
        np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None,
        dict[str, object], pd.Index
    ]:
        """
        Create matrices needed to train and test the forecaster for one-step-ahead
        predictions. Uses `_create_train_X_y` to work directly with numpy arrays,
        filters to step 1 only, and precomputes sample weights and fit kwargs
        (including categorical feature configuration) so they are computed once
        rather than per trial.

        Parameters
        ----------
        y : pandas Series
            Training time series.
        initial_train_size : int
            Initial size of the training set. It is the number of observations used
            to train the forecaster before making the first prediction.
        exog : pandas Series, pandas DataFrame, default None
            Exogenous variable/s included as predictor/s. Must have the same
            number of observations as `y` and their indexes must be aligned.
        
        Returns
        -------
        X_train : numpy ndarray
            Predictor values (step 1) used to train the model.
        y_train : numpy ndarray
            Target values related to each row of `X_train`.
        X_test : numpy ndarray
            Predictor values (step 1) used to test the model.
        y_test : numpy ndarray
            Target values related to each row of `X_test`.
        sample_weight : numpy ndarray, None
            Precomputed sample weights for training. `None` if no `weight_func`.
        fit_kwargs : dict
            Precomputed keyword arguments for `estimator.fit`, including
            categorical feature configuration.
        test_index : pandas Index
            Index of `y` of each row of `X_test`, used to find the forecast
            origin of each prediction in the metrics.
        
        """

        is_fitted = self.is_fitted
        self.is_fitted = False

        (
            X_train_autoreg,
            X_train_exog,
            X_train_calendar,
            y_train,
            train_index,
            _,
            categorical_features_names_in_,
            _,
            X_train_features_names_out_,
            _,
            _,
            _
        ) = self._create_train_X_y(
                y    = y.iloc[:initial_train_size],
                exog = exog.iloc[:initial_train_size] if exog is not None else None
            )

        test_init = initial_train_size - self.window_size
        self.is_fitted = True

        (
            X_test_autoreg,
            X_test_exog,
            X_test_calendar,
            y_test,
            test_index,
            *_
        ) = self._create_train_X_y(
                y    = y.iloc[test_init:],
                exog = exog.iloc[test_init:] if exog is not None else None
            )

        self.is_fitted = is_fitted

        # NOTE: Only step 1 is optimized in one-step-ahead validation.
        step = 1
        X_train, y_train = self._create_train_X_y_step(
                               X_train_autoreg  = X_train_autoreg,
                               X_train_exog     = X_train_exog,
                               X_train_calendar = X_train_calendar,
                               y_train          = y_train, 
                               step             = step,
                           )
        X_test, y_test = self._create_train_X_y_step(
                             X_train_autoreg  = X_test_autoreg, 
                             X_train_exog     = X_test_exog,
                             X_train_calendar = X_test_calendar,
                             y_train          = y_test, 
                             step             = step,
                         )

        X_train, y_train, train_index_step = self._filter_nan_X_y_step(
            X_train_step     = X_train,
            y_train_step     = y_train,
            train_index_step = train_index[step],
        )
        X_test, y_test, test_index_step = self._filter_nan_X_y_step(
            X_train_step     = X_test,
            y_train_step     = y_test,
            train_index_step = test_index[step],
        )

        sample_weight = self.create_sample_weights(X_train=train_index_step)

        if self.categorical_features is not None:
            fit_kwargs = configure_estimator_categorical_features(
                             estimator                      = self.estimators_[step],
                             categorical_features_names_in_ = categorical_features_names_in_,
                             X_train_features_names_out_    = X_train_features_names_out_,
                             fit_kwargs                     = {**self.fit_kwargs}
                         )
        else:
            fit_kwargs = {**self.fit_kwargs}

        X_train = cast_catboost_categorical_columns(
            X=X_train, fit_kwargs=fit_kwargs, estimator=self.estimators_[step]
        )
        X_test = cast_catboost_categorical_columns(
            X=X_test, fit_kwargs=fit_kwargs, estimator=self.estimators_[step]
        )

        return X_train, y_train, X_test, y_test, sample_weight, fit_kwargs, test_index_step

    def create_sample_weights(
        self,
        X_train: pd.DataFrame | pd.Index,
    ) -> np.ndarray:
        """
        Create weights for each observation according to the forecaster's attribute
        `weight_func`.

        Parameters
        ----------
        X_train : pandas DataFrame, pandas Index
            Dataframe created with `create_train_X_y` and `filter_train_X_y_for_step`
            methods, first return, or the index of the dataframe.

        Returns
        -------
        sample_weight : numpy ndarray
            Weights to use in `fit` method.

        """

        sample_weight = None

        if self.weight_func is not None:
            sample_weight = self.weight_func(
                X_train.index if isinstance(X_train, pd.DataFrame) else X_train
            )

        if sample_weight is not None:
            if np.isnan(sample_weight).any():
                raise ValueError(
                    "The resulting `sample_weight` cannot have NaN values."
                )
            if np.any(sample_weight < 0):
                raise ValueError(
                    "The resulting `sample_weight` cannot have negative values."
                )
            if np.sum(sample_weight) == 0:
                raise ValueError(
                    "The resulting `sample_weight` cannot be normalized because "
                    "the sum of the weights is zero."
                )

        return sample_weight

    @manage_warnings
    def fit(
        self,
        y: pd.Series,
        exog: pd.Series | pd.DataFrame | None = None,
        store_last_window: bool = True,
        store_in_sample_residuals: bool = False,
        random_state: int = 123,
        suppress_warnings: bool = False
    ) -> None:
        """
        Training Forecaster.

        Additional arguments to be passed to the `fit` method of the estimator 
        can be added with the `fit_kwargs` argument when initializing the forecaster.

        Parameters
        ----------
        y : pandas Series
            Training time series.
        exog : pandas Series, pandas DataFrame, default None
            Exogenous variable/s included as predictor/s. Must have the same
            number of observations as `y` and their indexes must be aligned so
            that y[i] is regressed on exog[i].
        store_last_window : bool, default True
            Whether or not to store the last window (`last_window_`) of training data.
        store_in_sample_residuals : bool, default False
            If `True`, in-sample residuals will be stored in the forecaster object
            after fitting (`in_sample_residuals_` and `in_sample_residuals_by_bin_`
            attributes).
            If `False`, only the intervals of the bins are stored.
        random_state : int, default 123
            Set a seed for the random generator so that the stored sample 
            residuals are always deterministic.
        suppress_warnings : bool, default False
            If `True`, skforecast warnings will be suppressed during the training 
            process. See skforecast.exceptions.warn_skforecast_categories for more
            information.

        Returns
        -------
        None
        
        """

        # Reset values in case the forecaster has already been fitted.
        self.last_window_                         = None
        self.index_type_                          = None
        self.index_freq_                          = None
        self.training_range_                      = None
        self.series_name_in_                      = None
        self.exog_in_                             = False
        self.exog_names_in_                       = None
        self.exog_type_in_                        = None
        self.exog_dtypes_in_                      = None
        self.exog_dtypes_out_                     = None
        self.categorical_features_names_in_       = None
        self.X_train_window_features_names_out_   = None
        self.X_train_calendar_features_names_out_ = None
        self.X_train_exog_names_out_              = None
        self.X_train_direct_exog_names_out_       = None
        self.X_train_features_names_out_          = None
        self.X_train_direct_features_names_out_   = None
        self.in_sample_residuals_                 = None
        self.in_sample_residuals_by_bin_          = None
        self.out_sample_residuals_                = None
        self.out_sample_residuals_by_bin_         = None
        self.binner_intervals_                    = None
        self.filter_train_X_y_index_cache_        = {}
        self.filter_train_X_y_columns_cache_      = {}
        self.is_fitted                            = False
        self.fit_date                             = None
        # NOTE: `self` is sent to every step task of `Parallel`, so the fitted
        # estimators of a previous fit would be serialized once per step.
        self.estimators_ = {step: clone(self.estimator) for step in self.steps}

        (
            X_train_autoreg,
            X_train_exog,
            X_train_calendar,
            y_train,
            train_index,
            exog_names_in_,
            categorical_features_names_in_,
            X_train_exog_names_out_,
            X_train_features_names_out_,
            X_train_direct_features_names_out_,
            exog_dtypes_in_,
            exog_dtypes_out_
        ) = self._create_train_X_y(y=y, exog=exog)

        if X_train_exog_names_out_ is not None:
            # NOTE: Need here as configure_estimator_categorical_features uses it
            self.categorical_features_names_in_ = categorical_features_names_in_

        results_fit = Parallel(n_jobs=self.n_jobs)(
            delayed(_fit_one_step_estimator)(
                forecaster                  = self,
                estimator                   = clone(self.estimator),
                X_train_autoreg             = X_train_autoreg,
                X_train_exog                = X_train_exog,
                X_train_calendar            = X_train_calendar,
                y_train                     = y_train,
                train_index                 = train_index,
                X_train_features_names_out_ = X_train_features_names_out_,
                step                        = step
            )
            for step in self.steps
        )

        self.estimators_ = {step: estimator for step, estimator, *_ in results_fit}

        if self._probabilistic_mode is not False:
            y_true = [y_true_step for _, _, y_true_step, _ in results_fit]
            y_pred = [y_pred_step for _, _, _, y_pred_step in results_fit]
            self._binning_in_sample_residuals(
                y_true                    = np.concatenate(y_true),
                y_pred                    = np.concatenate(y_pred),
                store_in_sample_residuals = store_in_sample_residuals,
                random_state              = random_state
            )
        
        self.X_train_features_names_out_ = X_train_features_names_out_
        self.X_train_direct_features_names_out_ = X_train_direct_features_names_out_

        self.is_fitted = True
        self.series_name_in_ = y.name if y.name is not None else 'y'
        self.fit_date = pd.Timestamp.today().strftime('%Y-%m-%d %H:%M:%S')
        self.training_range_ = y.index[[0, -1]]
        self.index_type_ = type(y.index)
        if isinstance(y.index, pd.DatetimeIndex):
            self.index_freq_ = y.index.freq
        else: 
            self.index_freq_ = y.index.step

        if exog is not None:
            self.exog_in_ = True
            self.exog_type_in_ = type(exog)
            self.exog_names_in_ = exog_names_in_
            self.exog_dtypes_in_ = exog_dtypes_in_
            self.exog_dtypes_out_ = exog_dtypes_out_
            self.X_train_exog_names_out_ = X_train_exog_names_out_

        if store_last_window:
            self.last_window_ = (
                y.iloc[-self.window_size:]
                .copy()
                .to_frame(name=y.name if y.name is not None else 'y')
            )

    def _binning_in_sample_residuals(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        store_in_sample_residuals: bool = False,
        random_state: int = 123
    ) -> None:
        """
        Bin residuals according to the predicted value each residual is
        associated with. First a `skforecast.preprocessing.QuantileBinner` object
        is fitted to the predicted values. Then, residuals are binned according
        to the predicted value each residual is associated with. Residuals are
        stored in the forecaster object as `in_sample_residuals_` and
        `in_sample_residuals_by_bin_`.

        `y_true` and `y_pred` assumed to be differentiated and or transformed
        according to the attributes `differentiation` and `transformer_y`.
        The number of residuals stored per bin is limited to 
        `10_000 // self.binner.n_bins_`. The total number of residuals stored is
        `10_000`.

        Parameters
        ----------
        y_true : numpy ndarray
            True values of the time series.
        y_pred : numpy ndarray
            Predicted values of the time series.
        store_in_sample_residuals : bool, default False
            If `True`, in-sample residuals will be stored in the forecaster object
            after fitting (`in_sample_residuals_` and `in_sample_residuals_by_bin_`
            attributes).
            If `False`, only the intervals of the bins are stored.
        random_state : int, default 123
            Set a seed for the random generator so that the stored sample 
            residuals are always deterministic.

        Returns
        -------
        None
        
        """

        residuals = y_true - y_pred

        if self._probabilistic_mode == "binned":
            self.binner.fit(y_pred)
            self.binner_intervals_ = self.binner.intervals_

        if store_in_sample_residuals:
            rng = np.random.default_rng(seed=random_state)
            if self._probabilistic_mode == "binned":
                bins = self.binner.transform(y_pred).astype(int)
                max_sample = 10_000 // self.binner.n_bins_

                self.in_sample_residuals_by_bin_ = {}
                for b in range(self.binner.n_bins_):
                    bin_residuals = residuals[bins == b]
                    if len(bin_residuals) > max_sample:
                        bin_residuals = bin_residuals[
                            rng.integers(low=0, high=len(bin_residuals), size=max_sample)
                        ]
                    self.in_sample_residuals_by_bin_[b] = bin_residuals
        
            if len(residuals) > 10_000:
                residuals = residuals[
                    rng.integers(low=0, high=len(residuals), size=10_000)
                ]

            self.in_sample_residuals_ = residuals

    def _create_predict_inputs(
        self,
        steps: int | list[int] | None = None,
        last_window: pd.Series | pd.DataFrame | None = None,
        exog: pd.Series | pd.DataFrame | None = None,
        predict_probabilistic: bool = False,
        use_in_sample_residuals: bool = True,
        use_binned_residuals: bool = True,
        check_inputs: bool = True
    ) -> tuple[list[np.ndarray], list[str], list[int], pd.Index, object | None]:
        """
        Create the inputs needed for the prediction process.
        
        Parameters
        ----------
        steps : int, list, None, default None
            Predict n steps. The value of `steps` must be less than or equal to the 
            value of steps defined when initializing the forecaster. Starts at 1.
        
            - If `int`: Only steps within the range of 1 to int are predicted.
            - If `list`: List of ints. Only the steps contained in the list 
            are predicted.
            - If `None`: As many steps are predicted as were defined at 
            initialization.
        last_window : pandas Series, pandas DataFrame, default None
            Series values used to create the predictors (lags) needed to 
            predict `steps`.
            If `last_window = None`, the values stored in `self.last_window_` are
            used to calculate the initial predictors, and the predictions start
            right after training data.
        exog : pandas Series, pandas DataFrame, default None
            Exogenous variable/s included as predictor/s.
        predict_probabilistic : bool, default False
            If `True`, the necessary checks for probabilistic predictions will be 
            performed.
        use_in_sample_residuals : bool, default True
            If `True`, residuals from the training data are used as proxy of
            prediction error to create predictions. 
            If `False`, out of sample residuals (calibration) are used. 
            Out-of-sample residuals must be precomputed using Forecaster's
            `set_out_sample_residuals()` method.
        use_binned_residuals : bool, default True
            If `True`, residuals are selected based on the predicted values 
            (binned selection).
            If `False`, residuals are selected randomly.
        check_inputs : bool, default True
            If `True`, the input is checked for possible warnings and errors 
            with the `check_predict_input` function. This argument is created 
            for internal use and is not recommended to be changed.

        Returns
        -------
        Xs : list
            List of numpy arrays with the predictors for each step. If
            differentiation is applied, the predictors of all the steps from 1
            to `max(steps)`, since their predictions are needed to revert the
            differentiation.
        Xs_col_names : list
            Names of the columns of the matrix created internally for prediction.
        steps : list
            Steps to predict.
        prediction_index : pandas Index
            Index of the predictions.
        differentiator : TimeSeriesDifferentiator, None
            A copy of the differentiator fitted with the last window values.
            `None` if no differentiation is applied. This is used to reverse
            the differentiation of predictions without mutating the forecaster's
            internal state.
        Xs_index : pandas Index
            Index of the rows of `Xs`, one per step predicted. With
            differentiation, it has the dates of all the steps from 1 to
            `max(steps)`, as `Xs`.
        
        """

        steps = prepare_steps_direct(
                    max_step = self.max_step,
                    steps    = steps
                )

        if last_window is None:
            last_window = self.last_window_

        # NOTE: `check_predict_input` returns the index of all the steps up to
        # `max(steps)` when it creates it to check `exog`, so it is not created
        # again.
        index_all_steps = None
        if check_inputs:
            index_all_steps = check_predict_input(
                forecaster_name = type(self).__name__,
                steps           = steps,
                is_fitted       = self.is_fitted,
                exog_in_        = self.exog_in_,
                index_type_     = self.index_type_,
                index_freq_     = self.index_freq_,
                window_size     = self.window_size,
                last_window     = last_window,
                exog            = exog,
                exog_names_in_  = self.exog_names_in_,
                max_step        = self.max_step
            )

            if predict_probabilistic:
                check_residuals_input(
                    forecaster_name              = type(self).__name__,
                    use_in_sample_residuals      = use_in_sample_residuals,
                    in_sample_residuals_         = self.in_sample_residuals_,
                    out_sample_residuals_        = self.out_sample_residuals_,
                    use_binned_residuals         = use_binned_residuals,
                    in_sample_residuals_by_bin_  = self.in_sample_residuals_by_bin_,
                    out_sample_residuals_by_bin_ = self.out_sample_residuals_by_bin_
                )

        # NOTE: The window stored in `fit` and the one of each backtesting fold
        # already have `window_size` rows: slicing them only costs time.
        last_window_values = last_window
        if len(last_window) > self.window_size:
            last_window_values = last_window.iloc[-self.window_size:]
        last_window_values = last_window_values.to_numpy(copy=True).ravel()
        last_window_values = transform_numpy(
                                 array             = last_window_values,
                                 transformer       = self.transformer_y,
                                 fit               = False,
                                 inverse_transform = False
                             )
        if self.differentiation is not None:
            # NOTE: Backtesting allows NaN predictions, which it handles when
            # calculating the metrics. `getattr` keeps forecasters saved with
            # previous versions, which do not have this attribute, working.
            if not getattr(self, '_allow_nan_predictions', False):
                _check_differentiation_last_values(
                    last_window_values = last_window_values,
                    last_window_index  = last_window.index[-self.window_size:],
                    order              = self.differentiation
                )
            differentiator = copy(self.differentiator)
            last_window_values = differentiator.fit_transform(last_window_values)
        else:
            differentiator = None

        X_autoreg = []
        Xs_col_names = []
        if self.lags is not None:
            X_lags = last_window_values[-self.lags]
            X_autoreg.append(X_lags)
            Xs_col_names.extend(self.lags_names)

        if self.window_features is not None:
            n_diff = 0 if self.differentiation is None else self.differentiation
            X_window_features = np.concatenate(
                [
                    wf.transform(last_window_values[n_diff:])
                    for wf in self.window_features
                ]
            )
            X_autoreg.append(X_window_features)
            Xs_col_names.extend(self.X_train_window_features_names_out_)

        X_autoreg = np.concatenate(X_autoreg).reshape(1, -1)

        exog_values = None
        if exog is not None:
            
            exog = input_to_frame(data=exog, input_name='exog')
            if exog.columns.tolist() != self.exog_names_in_:
                exog = exog[self.exog_names_in_]

            exog = transform_dataframe(
                       df                = exog,
                       transformer       = self.transformer_exog,
                       fit               = False,
                       inverse_transform = False
                   )

            if self.categorical_features is not None and self.categorical_features_names_in_:
                # NOTE: Without `transformer_exog`, `exog` can be the user's
                # object. A shallow copy protects it: assigning the encoded columns
                # replaces them, it never writes into the user's arrays.
                if self.transformer_exog is None:
                    exog = exog.copy(deep=False)
                exog[self.categorical_features_names_in_] = (
                    self.categorical_encoder.transform(
                        exog[self.categorical_features_names_in_]
                    )
                )

            # NOTE: Only check dtypes if they are not the same as seen in training
            # (compared as lists, which is faster than creating a dictionary in
            # each call). With the same dtypes, `check_exog` only warns about
            # missing values: it is skipped when the values, which are extracted
            # anyway, cannot have them (integer or boolean array) or are a float
            # array without NaN.
            exog_dtypes = exog.dtypes.tolist()
            exog_values = _exog_to_numpy(exog, dtypes=exog_dtypes)
            if not (
                exog_dtypes == list(self.exog_dtypes_out_.values())
                and exog.columns.tolist() == list(self.exog_dtypes_out_)
            ):
                check_exog_dtypes(exog=exog)
            elif not (
                exog_values.dtype.kind in 'iub'
                or (exog_values.dtype.kind == 'f' and not np.isnan(exog_values).any())
            ):
                check_exog(exog=exog, allow_nan=False)

            exog_values = exog_values[:max(steps), :]
            Xs_col_names = Xs_col_names + self.X_train_exog_names_out_

        if index_all_steps is None:
            index_all_steps = expand_index(
                                  index = last_window.index,
                                  steps = max(steps)
                              )
        if isinstance(last_window.index, pd.DatetimeIndex) and np.array_equal(
            steps, np.arange(min(steps), max(steps) + 1)
        ):
            # NOTE: Consecutive steps are selected with a slice to keep the freq.
            prediction_index = index_all_steps[min(steps) - 1:]
        else:
            prediction_index = index_all_steps[np.array(steps) - 1]

        # NOTE: Reverting the differentiation is a cumulative sum over the
        # predictions of all the steps from 1 to `max(steps)`, so the predictors
        # of all of them are created. The requested steps are selected after
        # reverting the differentiation.
        if differentiator is None:
            Xs_steps = steps
            Xs_index = prediction_index
        else:
            Xs_steps = list(range(1, max(steps) + 1))
            Xs_index = index_all_steps

        calendar_values = None
        if self.calendar_features is not None:
            # NOTE: Calendar features depend only on the predicted timestamp, so
            # they are computed directly on `Xs_index`. Row `i` already
            # corresponds to `Xs_steps[i]`, no per-step offset is needed.
            calendar_values = self.calendar_features.transform(
                Xs_index
            ).to_numpy()
            Xs_col_names = Xs_col_names + self.X_train_calendar_features_names_out_

        if exog_values is None and calendar_values is None:
            Xs = [X_autoreg] * len(Xs_steps)
        else:
            n_features_autoreg = X_autoreg.shape[1]
            n_exog = exog_values.shape[1] if exog_values is not None else 0
            n_calendar = calendar_values.shape[1] if calendar_values is not None else 0

            Xs_array = np.empty(
                (len(Xs_steps), n_features_autoreg + n_exog + n_calendar), dtype=float
            )
            Xs_array[:, :n_features_autoreg] = X_autoreg
            for i, step in enumerate(Xs_steps):
                offset = n_features_autoreg
                if exog_values is not None:
                    Xs_array[i, offset:offset + n_exog] = exog_values[step - 1, :]
                    offset += n_exog
                if calendar_values is not None:
                    Xs_array[i, offset:offset + n_calendar] = calendar_values[i, :]

            Xs = [Xs_array[i:i + 1] for i in range(len(Xs_steps))]

        return Xs, Xs_col_names, steps, prediction_index, differentiator, Xs_index

    def _direct_predict(
        self,
        steps: list[int],
        Xs: list[np.ndarray],
        Xs_index: pd.Index | None = None
    ) -> np.ndarray:
        """
        Generate predictions for the specified steps using the fitted estimators.
        
        This method optimizes prediction for common estimator types:
        - LinearModel: Uses direct dot product with coefficients
        - LGBMRegressor: Uses booster_.predict for faster inference
        - XGBRegressor: Uses get_booster().inplace_predict for faster inference
        - Other estimators: Uses standard predict method
        
        Parameters
        ----------
        steps : list[int]
            List of steps to predict. Each step corresponds to an estimator
            in `self.estimators_`.
        Xs : list[np.ndarray]
            List of numpy arrays with the predictors for each step.
            Each array has shape (1, n_features).
        Xs_index : pandas Index, default None
            Index of the rows of `Xs`, one per step in `steps`, used to give
            the date of the step in the error raised when a linear model gets
            NaN predictors.

        Returns
        -------
        predictions : numpy ndarray
            Predicted values for each step. Shape: (len(steps),)
        
        """

        estimators = [self.estimators_[step] for step in steps]

        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", 
                message="X does not have valid feature names", 
                category=UserWarning
            )
            predict_fns = [
                _build_predict_function(estimator=est, forecaster=self)
                for est in estimators
            ]
            predictions = np.empty(len(steps), dtype=float)
            for i, (fn, X, step) in enumerate(zip(predict_fns, Xs, steps)):
                try:
                    predictions[i] = fn(X).item()
                except _NonFinitePredictorsError as e:
                    date = Xs_index[i] if Xs_index is not None else None
                    raise ValueError(e.message(step=step, date=date)) from None

        return predictions

    @manage_warnings
    def create_predict_X(
        self,
        steps: int | list[int] | None = None,
        last_window: pd.Series | pd.DataFrame | None = None,
        exog: pd.Series | pd.DataFrame | None = None,
        check_inputs: bool = True,
        suppress_warnings: bool = False
    ) -> pd.DataFrame:
        """
        Create the predictors needed to predict `steps` ahead.
        
        Parameters
        ----------
        steps : int, list, None, default None
            Predict n steps. The value of `steps` must be less than or equal to the 
            value of steps defined when initializing the forecaster. Starts at 1.
        
            - If `int`: Only steps within the range of 1 to int are predicted.
            - If `list`: List of ints. Only the steps contained in the list 
            are predicted.
            - If `None`: As many steps are predicted as were defined at 
            initialization.
        last_window : pandas Series, pandas DataFrame, default None
            Series values used to create the predictors (lags) needed to 
            predict `steps`.
            If `last_window = None`, the values stored in `self.last_window_` are
            used to calculate the initial predictors, and the predictions start
            right after training data.
        exog : pandas Series, pandas DataFrame, default None
            Exogenous variable/s included as predictor/s.
        check_inputs : bool, default True
            If `True`, the input is checked for possible warnings and errors 
            with the `check_predict_input` function. This argument is created 
            for internal use and is not recommended to be changed.
        suppress_warnings : bool, default False
            If `True`, skforecast warnings are suppressed during execution.
            See `skforecast.exceptions.warn_skforecast_categories` for the
            list of warnings that are suppressed.

        Returns
        -------
        X_predict : pandas DataFrame
            Pandas DataFrame with the predictors for each step. The index 
            is the same as the prediction index.
        
        """
        
        (
            Xs,
            Xs_col_names,
            steps,
            prediction_index,
            differentiator,
            _
        ) = self._create_predict_inputs(
                steps        = steps,
                last_window  = last_window,
                exog         = exog,
                check_inputs = check_inputs
            )

        if differentiator is not None:
            # NOTE: With differentiation, `Xs` has the predictors of all the
            # steps from 1 to `max(steps)`. Only the requested steps are returned.
            Xs = [Xs[step - 1] for step in steps]

        X_predict = pd.DataFrame(
                        data    = np.concatenate(Xs, axis=0), 
                        columns = Xs_col_names, 
                        index   = prediction_index
                    )
        
        if self.exog_in_:
            X_predict_dtypes = {col: float for col in Xs_col_names}
            X_predict_dtypes.update(self.exog_dtypes_out_)
            X_predict = compat.astype(X_predict, X_predict_dtypes)
        
        if self.transformer_y is not None or self.differentiation is not None:
            warnings.warn(
                "The output matrix is in the transformed scale due to the "
                "inclusion of transformations or differentiation in the Forecaster. "
                "As a result, any predictions generated using this matrix will also "
                "be in the transformed scale. Please refer to the documentation "
                "for more details: "
                "https://skforecast.org/latest/user_guides/training-and-prediction-matrices.html",
                DataTransformationWarning
            )

        return X_predict

    @manage_warnings
    def predict(
        self,
        steps: int | list[int] | None = None,
        last_window: pd.Series | pd.DataFrame | None = None,
        exog: pd.Series | pd.DataFrame | None = None,
        check_inputs: bool = True,
        suppress_warnings: bool = False
    ) -> pd.Series:
        """
        Predict n steps ahead.

        Parameters
        ----------
        steps : int, list, None, default None
            Predict n steps. The value of `steps` must be less than or equal to the 
            value of steps defined when initializing the forecaster. Starts at 1.
        
            - If `int`: Only steps within the range of 1 to int are predicted.
            - If `list`: List of ints. Only the steps contained in the list 
            are predicted.
            - If `None`: As many steps are predicted as were defined at 
            initialization.
        last_window : pandas Series, pandas DataFrame, default None
            Series values used to create the predictors (lags) needed to 
            predict `steps`.
            If `last_window = None`, the values stored in` self.last_window_` are
            used to calculate the initial predictors, and the predictions start
            right after training data.
        exog : pandas Series, pandas DataFrame, default None
            Exogenous variable/s included as predictor/s.
        check_inputs : bool, default True
            If `True`, the input is checked for possible warnings and errors 
            with the `check_predict_input` function. This argument is created 
            for internal use and is not recommended to be changed.
        suppress_warnings : bool, default False
            If `True`, skforecast warnings are suppressed during execution.
            See `skforecast.exceptions.warn_skforecast_categories` for the
            list of warnings that are suppressed.

        Returns
        -------
        predictions : pandas Series
            Predicted values.

        """

        (
            Xs,
            _,
            steps,
            prediction_index,
            differentiator,
            Xs_index
        ) = self._create_predict_inputs(
                steps        = steps,
                last_window  = last_window,
                exog         = exog,
                check_inputs = check_inputs,
            )

        # NOTE: With differentiation, `Xs` has the predictors of all the steps
        # from 1 to `max(steps)`.
        Xs_steps = steps if differentiator is None else list(range(1, max(steps) + 1))
        predictions = self._direct_predict(
                          steps    = Xs_steps,
                          Xs       = Xs,
                          Xs_index = Xs_index
                      )

        if differentiator is not None:
            predictions = differentiator.inverse_transform_next_window(predictions)
            predictions = predictions[np.array(steps) - 1]

        predictions = transform_numpy(
                          array             = predictions,
                          transformer       = self.transformer_y,
                          fit               = False,
                          inverse_transform = True
                      )

        predictions = pd.Series(
                          data  = predictions,
                          index = prediction_index,
                          name  = 'pred'
                      )

        return predictions

    @manage_warnings
    def predict_bootstrapping(
        self,
        steps: int | list[int] | None = None,
        last_window: pd.Series | pd.DataFrame | None = None,
        exog: pd.Series | pd.DataFrame | None = None,
        n_boot: int = 250,
        use_in_sample_residuals: bool = True,
        use_binned_residuals: bool = True,
        random_state: int = 123,
        suppress_warnings: bool = False
    ) -> pd.DataFrame:
        """
        Generate multiple forecasting predictions using a bootstrapping process. 
        By sampling from a collection of past observed errors (the residuals),
        each iteration of bootstrapping generates a different set of predictions. 
        See the References section for more information. 
        
        Parameters
        ----------
        steps : int, list, None, default None
            Predict n steps. The value of `steps` must be less than or equal to the 
            value of steps defined when initializing the forecaster. Starts at 1.
        
            - If `int`: Only steps within the range of 1 to int are predicted.
            - If `list`: List of ints. Only the steps contained in the list 
            are predicted.
            - If `None`: As many steps are predicted as were defined at 
            initialization.
        last_window : pandas Series, pandas DataFrame, default None
            Series values used to create the predictors (lags) needed to 
            predict `steps`.
            If `last_window = None`, the values stored in` self.last_window_` are
            used to calculate the initial predictors, and the predictions start
            right after training data.
        exog : pandas Series, pandas DataFrame, default None
            Exogenous variable/s included as predictor/s.
        n_boot : int, default 250
            Number of bootstrapping iterations to perform when estimating prediction
            intervals.
        use_in_sample_residuals : bool, default True
            If `True`, residuals from the training data are used as proxy of
            prediction error to create predictions. 
            If `False`, out of sample residuals (calibration) are used. 
            Out-of-sample residuals must be precomputed using Forecaster's
            `set_out_sample_residuals()` method.
        use_binned_residuals : bool, default True
            If `True`, residuals are selected based on the predicted values 
            (binned selection).
            If `False`, residuals are selected randomly.
        random_state : int, default 123
            Seed for the random number generator to ensure reproducibility.
        suppress_warnings : bool, default False
            If `True`, skforecast warnings are suppressed during execution.
            See `skforecast.exceptions.warn_skforecast_categories` for the
            list of warnings that are suppressed.

        Returns
        -------
        boot_predictions : pandas DataFrame
            Predictions generated by bootstrapping.
            Shape: (steps, n_boot)

        References
        ----------
        .. [1] Forecasting: Principles and Practice (3rd ed) Rob J Hyndman and George Athanasopoulos.
               https://otexts.com/fpp3/prediction-intervals.html

        """

        (
            Xs,
            _,
            steps,
            prediction_index,
            differentiator,
            Xs_index
        ) = self._create_predict_inputs(
                steps                   = steps, 
                last_window             = last_window, 
                exog                    = exog,
                predict_probabilistic   = True, 
                use_in_sample_residuals = use_in_sample_residuals,
                use_binned_residuals    = use_binned_residuals
            )

        if use_in_sample_residuals:
            residuals = self.in_sample_residuals_
            residuals_by_bin = self.in_sample_residuals_by_bin_
        else:
            residuals = self.out_sample_residuals_
            residuals_by_bin = self.out_sample_residuals_by_bin_

        # NOTE: Predictors and residuals are transformed and differentiated.
        # With differentiation, `Xs` has the predictors of all the steps from 1
        # to `max(steps)`.
        Xs_steps = steps if differentiator is None else list(range(1, max(steps) + 1))
        predictions = self._direct_predict(
                          steps    = Xs_steps,
                          Xs       = Xs,
                          Xs_index = Xs_index
                      )
        
        rng = np.random.default_rng(seed=random_state)
        if not use_binned_residuals:
            sampled_residuals = residuals[
                rng.integers(low=0, high=residuals.size, size=(len(Xs_steps), n_boot))
            ]
        else:
            predicted_bins = self.binner.transform(predictions)
            sampled_residuals = np.full(
                                    shape      = (predicted_bins.size, n_boot),
                                    fill_value = np.nan,
                                    order      = 'C',
                                    dtype      = float
                                )
            for i, bin in enumerate(predicted_bins):
                sampled_residuals[i, :] = residuals_by_bin[bin][
                    rng.integers(low=0, high=residuals_by_bin[bin].size, size=n_boot)
                ]
        
        boot_predictions = np.tile(predictions, (n_boot, 1)).T
        boot_columns = [f"pred_boot_{i}" for i in range(n_boot)]
        boot_predictions = boot_predictions + sampled_residuals

        if differentiator is not None:
            boot_predictions = (
                differentiator.inverse_transform_next_window(boot_predictions)
            )
            boot_predictions = boot_predictions[np.array(steps) - 1]

        if self.transformer_y:
            boot_predictions = transform_numpy(
                                   array             = boot_predictions,
                                   transformer       = self.transformer_y,
                                   fit               = False,
                                   inverse_transform = True
                               )
    
        boot_predictions = pd.DataFrame(
                               data    = boot_predictions,
                               index   = prediction_index,
                               columns = boot_columns
                           )
        
        return boot_predictions
    
    def _predict_interval_conformal(
        self,
        steps: int | list[int] | None = None,
        last_window: pd.Series | pd.DataFrame | None = None,
        exog: pd.Series | pd.DataFrame | None = None,
        nominal_coverage: float = 0.95,
        use_in_sample_residuals: bool = True,
        use_binned_residuals: bool = True
    ) -> pd.DataFrame:
        """
        Generate prediction intervals using the conformal prediction 
        split method [1]_.

        Parameters
        ----------
        steps : int, list, None, default None
            Predict n steps. The value of `steps` must be less than or equal to the 
            value of steps defined when initializing the forecaster. Starts at 1.
        
            - If `int`: Only steps within the range of 1 to int are predicted.
            - If `list`: List of ints. Only the steps contained in the list 
            are predicted.
            - If `None`: As many steps are predicted as were defined at 
            initialization.
        last_window : pandas Series, pandas DataFrame, default None
            Series values used to create the predictors (lags) needed to 
            predict `steps`.
            If `last_window = None`, the values stored in` self.last_window_` are
            used to calculate the initial predictors, and the predictions start
            right after training data.
        exog : pandas Series, pandas DataFrame, default None
            Exogenous variable/s included as predictor/s.
        nominal_coverage : float, default 0.95
            Nominal coverage, also known as expected coverage, of the prediction
            intervals. Must be between 0 and 1.
        use_in_sample_residuals : bool, default True
            If `True`, residuals from the training data are used as proxy of
            prediction error to create predictions. 
            If `False`, out of sample residuals (calibration) are used. 
            Out-of-sample residuals must be precomputed using Forecaster's
            `set_out_sample_residuals()` method.
        use_binned_residuals : bool, default True
            If `True`, residuals are selected based on the predicted values 
            (binned selection).
            If `False`, residuals are selected randomly.

        Returns
        -------
        predictions : pandas DataFrame
            Values predicted by the forecaster and their estimated interval.

            - pred: predictions.
            - lower_bound: lower bound of the interval.
            - upper_bound: upper bound of the interval.

        References
        ----------
        .. [1] MAPIE - Model Agnostic Prediction Interval Estimator.
               https://mapie.readthedocs.io/en/stable/content/conformal-prediction/regression/#2-the-split-method

        """

        (
            Xs,
            _,
            steps,
            prediction_index,
            differentiator,
            Xs_index
        ) = self._create_predict_inputs(
                steps                   = steps, 
                last_window             = last_window, 
                exog                    = exog,
                predict_probabilistic   = True, 
                use_in_sample_residuals = use_in_sample_residuals,
                use_binned_residuals    = use_binned_residuals
            )

        if use_in_sample_residuals:
            residuals = self.in_sample_residuals_
            residuals_by_bin = self.in_sample_residuals_by_bin_
        else:
            residuals = self.out_sample_residuals_
            residuals_by_bin = self.out_sample_residuals_by_bin_

        # NOTE: Predictors and residuals are transformed and differentiated.
        # With differentiation, `Xs` has the predictors of all the steps from 1
        # to `max(steps)`.
        Xs_steps = steps if differentiator is None else list(range(1, max(steps) + 1))
        predictions = self._direct_predict(
                          steps    = Xs_steps,
                          Xs       = Xs,
                          Xs_index = Xs_index
                      )
        
        if use_binned_residuals:
            correction_factor_by_bin = {
                k: np.quantile(np.abs(v), nominal_coverage)
                for k, v in residuals_by_bin.items()
            }
            replace_func = np.vectorize(lambda x: correction_factor_by_bin[x])
            predictions_bin = self.binner.transform(predictions)
            correction_factor = replace_func(predictions_bin)
        else:
            correction_factor = np.quantile(np.abs(residuals), nominal_coverage)

        if differentiator is not None:
            predictions = differentiator.inverse_transform_next_window(predictions)
            correction_factor = scale_correction_factor_differentiation(
                correction_factor     = correction_factor,
                steps                 = len(predictions),
                differentiation_order = self.differentiation
            )
            predictions = predictions[np.array(steps) - 1]
            correction_factor = correction_factor[np.array(steps) - 1]

        lower_bound = predictions - correction_factor
        upper_bound = predictions + correction_factor
        predictions = np.column_stack([predictions, lower_bound, upper_bound])
        
        if self.transformer_y:
            predictions = transform_numpy(
                              array             = predictions,
                              transformer       = self.transformer_y,
                              fit               = False,
                              inverse_transform = True
                          )
        
        predictions = pd.DataFrame(
                          data    = predictions,
                          index   = prediction_index,
                          columns = ["pred", "lower_bound", "upper_bound"]
                      )

        return predictions

    @manage_warnings
    def predict_interval(
        self,
        steps: int | list[int] | None = None,
        last_window: pd.Series | pd.DataFrame | None = None,
        exog: pd.Series | pd.DataFrame | None = None,
        method: str = 'bootstrapping',
        interval: float | list[float] | tuple[float, ...] = [0.05, 0.95],
        n_boot: int = 250,
        use_in_sample_residuals: bool = True,
        use_binned_residuals: bool = True,
        random_state: int = 123,
        suppress_warnings: bool = False
    ) -> pd.DataFrame:
        """
        Predict n steps ahead and estimate prediction intervals using either 
        bootstrapping or conformal prediction methods. Refer to the References 
        section for additional details on these methods.
        
        Parameters
        ----------
        steps : int, list, None, default None
            Predict n steps. The value of `steps` must be less than or equal to the 
            value of steps defined when initializing the forecaster. Starts at 1.
        
            - If `int`: Only steps within the range of 1 to int are predicted.
            - If `list`: List of ints. Only the steps contained in the list 
            are predicted.
            - If `None`: As many steps are predicted as were defined at 
            initialization.
        last_window : pandas Series, pandas DataFrame, default None
            Series values used to create the predictors (lags) needed to 
            predict `steps`.
            If `last_window = None`, the values stored in` self.last_window_` are
            used to calculate the initial predictors, and the predictions start
            right after training data.
        exog : pandas Series, pandas DataFrame, default None
            Exogenous variable/s included as predictor/s.
        method : str, default 'bootstrapping'
            Technique used to estimate prediction intervals. Available options:

            - 'bootstrapping': Bootstrapping is used to generate prediction 
            intervals [1]_.
            - 'conformal': Employs the conformal prediction split method for 
            interval estimation [2]_.
        interval : float, list, tuple, default [0.05, 0.95]
            Confidence level of the prediction interval. Interpretation depends 
            on the method used:
            
            - If `float`, represents the nominal (expected) coverage (between 0 
            and 1). For instance, `interval=0.95` corresponds to `[0.025, 0.975]` 
            quantiles.
            - If `list` or `tuple`, defines the exact quantiles to compute, which 
            must be between 0 and 1 inclusive. For example, interval 
            of 95% should be as `interval = [0.025, 0.975]`.
            - When using `method='conformal'`, the interval must be a float or 
            a list/tuple defining a symmetric interval.

            **Changed in version 0.23.0:** `interval` is now expressed as
            quantiles (0-1) instead of percentiles (0-100). Passing percentiles
            is not longer supported and will raise a `ValueError`.
        n_boot : int, default 250
            Number of bootstrapping iterations to perform when estimating prediction
            intervals.
        use_in_sample_residuals : bool, default True
            If `True`, residuals from the training data are used as proxy of
            prediction error to create predictions. 
            If `False`, out of sample residuals (calibration) are used. 
            Out-of-sample residuals must be precomputed using Forecaster's
            `set_out_sample_residuals()` method.
        use_binned_residuals : bool, default True
            If `True`, residuals are selected based on the predicted values 
            (binned selection).
            If `False`, residuals are selected randomly.
        random_state : int, default 123
            Seed for the random number generator to ensure reproducibility.
        suppress_warnings : bool, default False
            If `True`, skforecast warnings are suppressed during execution.
            See `skforecast.exceptions.warn_skforecast_categories` for the
            list of warnings that are suppressed.

        Returns
        -------
        predictions : pandas DataFrame
            Values predicted by the forecaster and their estimated interval.

            - pred: predictions.
            - lower_bound: lower bound of the interval.
            - upper_bound: upper bound of the interval.

        References
        ----------
        .. [1] Forecasting: Principles and Practice (3rd ed) Rob J Hyndman and George Athanasopoulos.
               https://otexts.com/fpp3/prediction-intervals.html
        
        .. [2] MAPIE - Model Agnostic Prediction Interval Estimator.
               https://mapie.readthedocs.io/en/stable/content/conformal-prediction/regression/#2-the-split-method
    
        """

        if method == "bootstrapping":
            
            if isinstance(interval, (list, tuple)):
                check_interval(interval=interval, ensure_symmetric_intervals=False)
                interval = np.array(interval)
            else:
                check_interval(alpha=interval, alpha_literal='interval')
                interval = np.array([0.5 - interval / 2, 0.5 + interval / 2])

            boot_predictions = self.predict_bootstrapping(
                                   steps                   = steps,
                                   last_window             = last_window,
                                   exog                    = exog,
                                   n_boot                  = n_boot,
                                   random_state            = random_state,
                                   use_in_sample_residuals = use_in_sample_residuals,
                                   use_binned_residuals    = use_binned_residuals,
                                   suppress_warnings       = suppress_warnings
                               )
    
            predictions = self.predict(
                              steps             = steps,
                              last_window       = last_window,
                              exog              = exog,
                              check_inputs      = False,
                              suppress_warnings = suppress_warnings
                          )
    
            predictions_interval = boot_predictions.quantile(q=interval, axis=1).transpose()
            predictions_interval.columns = ['lower_bound', 'upper_bound']
            predictions = pd.concat((predictions, predictions_interval), axis=1)

        elif method == 'conformal':

            if isinstance(interval, (list, tuple)):
                check_interval(interval=interval, ensure_symmetric_intervals=True)
                nominal_coverage = interval[1] - interval[0]
            else:
                check_interval(alpha=interval, alpha_literal='interval')
                nominal_coverage = interval
            
            predictions = self._predict_interval_conformal(
                              steps                   = steps,
                              last_window             = last_window,
                              exog                    = exog,
                              nominal_coverage        = nominal_coverage,
                              use_in_sample_residuals = use_in_sample_residuals,
                              use_binned_residuals    = use_binned_residuals
                          )
        else:
            raise ValueError(
                f"Invalid `method` '{method}'. Choose 'bootstrapping' or 'conformal'."
            )

        return predictions

    @manage_warnings
    def predict_quantiles(
        self,
        steps: int | list[int] | None = None,
        last_window: pd.Series | pd.DataFrame | None = None,
        exog: pd.Series | pd.DataFrame | None = None,
        quantiles: list[float] | tuple[float, ...] = [0.05, 0.5, 0.95],
        n_boot: int = 250,
        use_in_sample_residuals: bool = True,
        use_binned_residuals: bool = True,
        random_state: int = 123,
        suppress_warnings: bool = False
    ) -> pd.DataFrame:
        """
        Calculate the specified quantiles for each step. After generating 
        multiple forecasting predictions through a bootstrapping process, each 
        quantile is calculated for each step.
        
        Parameters
        ----------
        steps : int, list, None, default None
            Predict n steps. The value of `steps` must be less than or equal to the 
            value of steps defined when initializing the forecaster. Starts at 1.
        
            - If `int`: Only steps within the range of 1 to int are predicted.
            - If `list`: List of ints. Only the steps contained in the list 
            are predicted.
            - If `None`: As many steps are predicted as were defined at 
            initialization.
        last_window : pandas Series, pandas DataFrame, default None
            Series values used to create the predictors (lags) needed to 
            predict `steps`.
            If `last_window = None`, the values stored in` self.last_window_` are
            used to calculate the initial predictors, and the predictions start
            right after training data.
        exog : pandas Series, pandas DataFrame, default None
            Exogenous variable/s included as predictor/s.
        quantiles : list, tuple, default [0.05, 0.5, 0.95]
            Sequence of quantiles to compute, which must be between 0 and 1 
            inclusive. For example, quantiles of 0.05, 0.5 and 0.95 should be as 
            `quantiles = [0.05, 0.5, 0.95]`.
        n_boot : int, default 250
            Number of bootstrapping iterations to perform when estimating quantiles.
        use_in_sample_residuals : bool, default True
            If `True`, residuals from the training data are used as proxy of
            prediction error to create predictions. 
            If `False`, out of sample residuals (calibration) are used. 
            Out-of-sample residuals must be precomputed using Forecaster's
            `set_out_sample_residuals()` method.
        use_binned_residuals : bool, default True
            If `True`, residuals are selected based on the predicted values 
            (binned selection).
            If `False`, residuals are selected randomly.
        random_state : int, default 123
            Seed for the random number generator to ensure reproducibility.
        suppress_warnings : bool, default False
            If `True`, skforecast warnings are suppressed during execution.
            See `skforecast.exceptions.warn_skforecast_categories` for the
            list of warnings that are suppressed.

        Returns
        -------
        predictions : pandas DataFrame
            Quantiles predicted by the forecaster.

        References
        ----------
        .. [1] Forecasting: Principles and Practice (3rd ed) Rob J Hyndman and George Athanasopoulos.
               https://otexts.com/fpp3/prediction-intervals.html
        
        """
        
        check_interval(quantiles=quantiles)

        predictions = self.predict_bootstrapping(
                          steps                   = steps,
                          last_window             = last_window,
                          exog                    = exog,
                          n_boot                  = n_boot,
                          random_state            = random_state,
                          use_in_sample_residuals = use_in_sample_residuals,
                          use_binned_residuals    = use_binned_residuals,
                          suppress_warnings       = suppress_warnings
                      )

        predictions = predictions.quantile(q=quantiles, axis=1).transpose()
        predictions.columns = [f'q_{q}' for q in quantiles]

        return predictions
    
    @manage_warnings
    def predict_dist(
        self,
        distribution: object,
        steps: int | list[int] | None = None,
        last_window: pd.Series | pd.DataFrame | None = None,
        exog: pd.Series | pd.DataFrame | None = None,
        n_boot: int = 250,
        use_in_sample_residuals: bool = True,
        use_binned_residuals: bool = True,
        random_state: int = 123,
        suppress_warnings: bool = False
    ) -> pd.DataFrame:
        """
        Fit a given probability distribution for each step. After generating 
        multiple forecasting predictions through a bootstrapping process, each 
        step is fitted to the given distribution.
        
        Parameters
        ----------
        distribution : object
            A distribution object from scipy.stats with methods `_pdf` and `fit`. 
            For example scipy.stats.norm.
        steps : int, list, None, default None
            Predict n steps. The value of `steps` must be less than or equal to the 
            value of steps defined when initializing the forecaster. Starts at 1.
        
            - If `int`: Only steps within the range of 1 to int are predicted.
            - If `list`: List of ints. Only the steps contained in the list 
            are predicted.
            - If `None`: As many steps are predicted as were defined at 
            initialization.
        last_window : pandas Series, pandas DataFrame, default None
            Series values used to create the predictors (lags) needed to 
            predict `steps`.
            If `last_window = None`, the values stored in` self.last_window_` are
            used to calculate the initial predictors, and the predictions start
            right after training data.
        exog : pandas Series, pandas DataFrame, default None
            Exogenous variable/s included as predictor/s.
        n_boot : int, default 250
            Number of bootstrapping iterations to perform when estimating prediction
            intervals.
        use_in_sample_residuals : bool, default True
            If `True`, residuals from the training data are used as proxy of
            prediction error to create predictions. 
            If `False`, out of sample residuals (calibration) are used. 
            Out-of-sample residuals must be precomputed using Forecaster's
            `set_out_sample_residuals()` method.
        use_binned_residuals : bool, default True
            If `True`, residuals are selected based on the predicted values 
            (binned selection).
            If `False`, residuals are selected randomly.
        random_state : int, default 123
            Seed for the random number generator to ensure reproducibility.
        suppress_warnings : bool, default False
            If `True`, skforecast warnings are suppressed during execution.
            See `skforecast.exceptions.warn_skforecast_categories` for the
            list of warnings that are suppressed.

        Returns
        -------
        predictions : pandas DataFrame
            Distribution parameters estimated for each step.

        References
        ----------
        .. [1] Forecasting: Principles and Practice (3rd ed) Rob J Hyndman and George Athanasopoulos.
               https://otexts.com/fpp3/prediction-intervals.html

        """

        if not hasattr(distribution, "_pdf") or not callable(getattr(distribution, "fit", None)):
            raise TypeError(
                "`distribution` must be a valid probability distribution object "
                "from scipy.stats, with methods `_pdf` and `fit`."
            )
        
        predictions = self.predict_bootstrapping(
                          steps                   = steps,
                          last_window             = last_window,
                          exog                    = exog,
                          n_boot                  = n_boot,
                          random_state            = random_state,
                          use_in_sample_residuals = use_in_sample_residuals,
                          use_binned_residuals    = use_binned_residuals,
                          suppress_warnings       = suppress_warnings
                      )       

        param_names = [
            p for p in inspect.signature(distribution._pdf).parameters
            if not p == 'x'
        ] + ["loc", "scale"]

        predictions[param_names] = (
            predictions.apply(
                lambda x: distribution.fit(x), axis=1, result_type='expand'
            )
        )
        predictions = predictions[param_names]

        return predictions

    def set_params(
        self, 
        params: dict[str, Any]
    ) -> None:
        """
        Set new values to the parameters of the scikit-learn model stored in the
        forecaster. It is important to note that all models share the same 
        configuration of parameters and hyperparameters. After calling this method, 
        the forecaster is reset to an unfitted state. The `fit` method must be 
        called before prediction.
        
        Parameters
        ----------
        params : dict
            Parameters values.

        Returns
        -------
        None
        
        """

        self.estimator = clone(self.estimator)
        self.estimator.set_params(**params)
        self.estimators_ = {
            step: clone(self.estimator)
            for step in self.steps
        }
        self.is_fitted = False

    def set_lags(
        self, 
        lags: int | list[int] | np.ndarray | range | None = None
    ) -> None:
        """
        Set new value to the attribute `lags`. Attributes `lags_names`, 
        `max_lag` and `window_size` are also updated.
        After calling this method, the forecaster is reset to an unfitted
        state. The `fit` method must be called before prediction.
        
        Parameters
        ----------
        lags : int, list, numpy ndarray, range, default None
            Lags used as predictors. Index starts at 1, so lag 1 is equal to t-1. 
        
            - `int`: include lags from 1 to `lags` (included).
            - `list`, `1d numpy ndarray` or `range`: include only lags present in 
            `lags`, all elements must be int.
            - `None`: no lags are included as predictors. 

        Returns
        -------
        None
        
        """

        if self.window_features is None and lags is None:
            raise ValueError(
                "At least one of the arguments `lags` or `window_features` "
                "must be different from None. This is required to create the "
                "predictors used in training the forecaster."
            )
        
        self.lags, self.lags_names, self.max_lag = initialize_lags(type(self).__name__, lags)
        self.lags_are_contiguous = (
            self.lags is not None
            and np.array_equal(self.lags, np.arange(1, self.max_lag + 1))
        )
        self.window_size = max(
            [ws for ws in [self.max_lag, self.max_size_window_features] 
             if ws is not None]
        )
        if self.differentiation is not None:
            self.window_size += self.differentiation
            self.differentiator.set_params(window_size=self.window_size)
        
        self.filter_train_X_y_index_cache_ = {}
        self.filter_train_X_y_columns_cache_ = {}

        self.is_fitted = False

    def set_window_features(
        self, 
        window_features: object | list[object] | None = None
    ) -> None:
        """
        Set new value to the attribute `window_features`. Attributes 
        `max_size_window_features`, `window_features_names`, 
        `window_features_class_names` and `window_size` are also updated.
        After calling this method, the forecaster is reset to an unfitted
        state. The `fit` method must be called before prediction.
        
        Parameters
        ----------
        window_features : object, list, default None
            Instance or list of instances used to create window features. Window features
            are created from the original time series and are included as predictors.

        Returns
        -------
        None
        
        """

        if window_features is None and self.lags is None:
            raise ValueError(
                "At least one of the arguments `lags` or `window_features` "
                "must be different from None. This is required to create the "
                "predictors used in training the forecaster."
            )
        
        self.window_features, self.window_features_names, self.max_size_window_features = (
            initialize_window_features(window_features)
        )
        self.window_features_class_names = None
        if window_features is not None:
            self.window_features_class_names = [
                type(wf).__name__ for wf in self.window_features
            ] 
        self.window_size = max(
            [ws for ws in [self.max_lag, self.max_size_window_features] 
             if ws is not None]
        )
        if self.differentiation is not None:
            self.window_size += self.differentiation   
            self.differentiator.set_params(window_size=self.window_size)
        
        self.filter_train_X_y_index_cache_ = {}
        self.filter_train_X_y_columns_cache_ = {}

        self.is_fitted = False

    def set_fit_kwargs(
        self, 
        fit_kwargs: dict[str, Any]
    ) -> None:
        """
        Set new values for the additional keyword arguments passed to the `fit` 
        method of the estimator.
        
        Parameters
        ----------
        fit_kwargs : dict
            Dict of the form {"argument": new_value}.

        Returns
        -------
        None
        
        """

        self.fit_kwargs = check_select_fit_kwargs(self.estimator, fit_kwargs=fit_kwargs)

    @manage_warnings
    def set_in_sample_residuals(
        self,
        y: pd.Series,
        exog: pd.Series | pd.DataFrame | None = None,
        random_state: int = 123,
        suppress_warnings: bool = False
    ) -> None:
        """
        Set in-sample residuals in case they were not calculated during the
        training process. 
        
        In-sample residuals are calculated as the difference between the true 
        values and the predictions made by the forecaster using the training 
        data. The following internal attributes are updated:

        + `in_sample_residuals_`: residuals stored in a numpy ndarray.
        + `binner_intervals_`: intervals used to bin the residuals are calculated
        using the quantiles of the predicted values.
        + `in_sample_residuals_by_bin_`: residuals are binned according to the
        predicted value they are associated with and stored in a dictionary, where
        the keys are the intervals of the predicted values and the values are
        the residuals associated with that range. 

        A total of 10_000 residuals are stored in the attribute `in_sample_residuals_`.
        If the number of residuals is greater than 10_000, a random sample of
        10_000 residuals is stored. The number of residuals stored per bin is
        limited to `10_000 // self.binner.n_bins_`.
        
        Parameters
        ----------
        y : pandas Series
            Training time series.
        exog : pandas Series, pandas DataFrame, default None
            Exogenous variable/s included as predictor/s. Must have the same
            number of observations as `y` and their indexes must be aligned so
            that y[i] is regressed on exog[i].
        random_state : int, default 123
            Sets a seed to the random sampling for reproducible output.
        suppress_warnings : bool, default False
            If `True`, skforecast warnings will be suppressed during the sampling 
            process. See skforecast.exceptions.warn_skforecast_categories for more
            information.

        Returns
        -------
        None

        """

        if not self.is_fitted:
            raise NotFittedError(
                "This forecaster is not fitted yet. Call `fit` with appropriate "
                "arguments before using `set_in_sample_residuals()`."
            )
        
        check_y(y=y, allow_nan=True)
        y_index_range = check_extract_values_and_index(
            data=y, data_label='`y`', return_values=False
        )[1][[0, -1]]
        if not y_index_range.equals(self.training_range_):
            raise IndexError(
                f"The index range of `y` does not match the range "
                f"used during training. Please ensure the index is aligned "
                f"with the training data.\n"
                f"    Expected : {self.training_range_}\n"
                f"    Received : {y_index_range}"
            )
        
        # NOTE: This attributes are modified in _create_train_X_y, store original values
        original_exog_in_ = self.exog_in_
        original_X_train_window_features_names_out_ = self.X_train_window_features_names_out_
        original_X_train_direct_exog_names_out_ = self.X_train_direct_exog_names_out_
        original_X_train_calendar_features_names_out_ = self.X_train_calendar_features_names_out_
        
        (
            X_train_autoreg,
            X_train_exog,
            X_train_calendar,
            y_train,
            _,
            _,
            _,
            _,
            _,
            X_train_direct_features_names_out_,
            _,
            _
        ) = self._create_train_X_y(y=y, exog=exog)
            
        if not X_train_direct_features_names_out_ == self.X_train_direct_features_names_out_:

            # NOTE: Reset attributes modified in _create_train_X_y to their original values
            self.exog_in_ = original_exog_in_
            self.X_train_window_features_names_out_ = original_X_train_window_features_names_out_
            self.X_train_direct_exog_names_out_ = original_X_train_direct_exog_names_out_
            self.X_train_calendar_features_names_out_ = original_X_train_calendar_features_names_out_

            raise ValueError(
                f"Feature mismatch detected after matrix creation. The features "
                f"generated from the provided data do not match those used during "
                f"the training process. To correctly set in-sample residuals, "
                f"ensure that the same data and preprocessing steps are applied.\n"
                f"    Expected output : {self.X_train_direct_features_names_out_}\n"
                f"    Current output  : {X_train_direct_features_names_out_}"
            )
        
        y_true_steps = []
        y_pred_steps = []
        self.in_sample_residuals_ = {}
        for step in self.steps:
            X_train_step, y_train_step = self._create_train_X_y_step(
                                             X_train_autoreg  = X_train_autoreg,
                                             X_train_exog     = X_train_exog,
                                             X_train_calendar = X_train_calendar,
                                             y_train          = y_train,
                                             step             = step,
                                         )
            X_train_step, y_train_step, _ = self._filter_nan_X_y_step(
                                                X_train_step = X_train_step,
                                                y_train_step = y_train_step,
                                            )

            # NOTE: Same cast as in `fit`, with the categorical features of the
            # fitted estimator of the step.
            cat_indices = _get_catboost_cat_feature_indices(self.estimators_[step])
            if len(cat_indices) > 0:
                X_train_step = cast_catboost_categorical_columns(
                    X          = X_train_step,
                    fit_kwargs = {'cat_features': cat_indices},
                    estimator  = self.estimators_[step]
                )

            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message="X does not have valid feature names",
                    category=UserWarning
                )
                y_pred = self.estimators_[step].predict(X_train_step)
            
            y_true_steps.append(y_train_step)
            y_pred_steps.append(y_pred)

        self._binning_in_sample_residuals(
            y_true                    = np.concatenate(y_true_steps),
            y_pred                    = np.concatenate(y_pred_steps),
            store_in_sample_residuals = True,
            random_state              = random_state
        )

        # NOTE: Reset attributes modified in _create_train_X_y to their original values
        self.exog_in_ = original_exog_in_
        self.X_train_window_features_names_out_ = original_X_train_window_features_names_out_
        self.X_train_direct_exog_names_out_ = original_X_train_direct_exog_names_out_
        self.X_train_calendar_features_names_out_ = original_X_train_calendar_features_names_out_

    def set_out_sample_residuals(
        self,
        y_true: np.ndarray | pd.Series,
        y_pred: np.ndarray | pd.Series,
        append: bool = False,
        random_state: int = 123
    ) -> None:
        """
        Set new values to the attribute `out_sample_residuals_`. Out of sample
        residuals are meant to be calculated using observations that did not
        participate in the training process. `y_true` and `y_pred` are expected
        to be in the original scale of the time series. Residuals are calculated
        as `y_true` - `y_pred`, after applying the necessary transformations and
        differentiations if the forecaster includes them (`self.transformer_y`
        and `self.differentiation`). Two internal attributes are updated:

        + `out_sample_residuals_`: residuals stored in a numpy ndarray.
        + `out_sample_residuals_by_bin_`: residuals are binned according to the
        predicted value they are associated with and stored in a dictionary, where
        the keys are the  intervals of the predicted values and the values are
        the residuals associated with that range. If a bin binning is empty, it
        is filled with a random sample of residuals from other bins. This is done
        to ensure that all bins have at least one residual and can be used in the
        prediction process.

        A total of 10_000 residuals are stored in the attribute `out_sample_residuals_`.
        If the number of residuals is greater than 10_000, a random sample of
        10_000 residuals is stored. The number of residuals stored per bin is
        limited to `10_000 // self.binner.n_bins_`.
        
        Parameters
        ----------
        y_true : numpy ndarray, pandas Series
            True values of the time series from which the residuals have been
            calculated.
        y_pred : numpy ndarray, pandas Series
            Predicted values of the time series.
        append : bool, default False
            If `True`, new residuals are added to the once already stored in the
            forecaster. If after appending the new residuals, the limit of
            `10_000 // self.binner.n_bins_` values per bin is reached, a random
            sample of residuals is stored.
        random_state : int, default 123
            Sets a seed to the random sampling for reproducible output.

        Returns
        -------
        None

        """

        if not self.is_fitted:
            raise NotFittedError(
                "This forecaster is not fitted yet. Call `fit` with appropriate "
                "arguments before using `set_out_sample_residuals()`."
            )

        if not isinstance(y_true, (np.ndarray, pd.Series)):
            raise TypeError(
                f"`y_true` argument must be `numpy ndarray` or `pandas Series`. "
                f"Got {type(y_true)}."
            )
        
        if not isinstance(y_pred, (np.ndarray, pd.Series)):
            raise TypeError(
                f"`y_pred` argument must be `numpy ndarray` or `pandas Series`. "
                f"Got {type(y_pred)}."
            )
        
        if len(y_true) != len(y_pred):
            raise ValueError(
                f"`y_true` and `y_pred` must have the same length. "
                f"Got {len(y_true)} and {len(y_pred)}."
            )
        
        if isinstance(y_true, pd.Series) and isinstance(y_pred, pd.Series):
            if not y_true.index.equals(y_pred.index):
                raise ValueError(
                    "`y_true` and `y_pred` must have the same index."
                )
        
        if not isinstance(y_pred, np.ndarray):
            y_pred = y_pred.to_numpy()
        if not isinstance(y_true, np.ndarray):
            y_true = y_true.to_numpy()

        if self.transformer_y:
            y_true = transform_numpy(
                         array             = y_true,
                         transformer       = self.transformer_y,
                         fit               = False,
                         inverse_transform = False
                     )
            y_pred = transform_numpy(
                         array             = y_pred,
                         transformer       = self.transformer_y,
                         fit               = False,
                         inverse_transform = False
                     )
        
        if self.differentiation is not None:
            differentiator = copy(self.differentiator)
            differentiator.set_params(window_size=None)
            y_true = differentiator.fit_transform(y_true)[self.differentiation:]
            y_pred = differentiator.fit_transform(y_pred)[self.differentiation:]

        data = pd.DataFrame(
            {'prediction': y_pred, 'residuals': y_true - y_pred}
        ).dropna()
        y_pred = data['prediction'].to_numpy()
        residuals = data['residuals'].to_numpy()

        data['bin'] = self.binner.transform(y_pred).astype(int)
        residuals_by_bin = data.groupby('bin')['residuals'].apply(np.array).to_dict()
        
        out_sample_residuals = (
            np.array([]) 
            if self.out_sample_residuals_ is None
            else self.out_sample_residuals_
        )
        out_sample_residuals_by_bin = (
            {} 
            if self.out_sample_residuals_by_bin_ is None
            else self.out_sample_residuals_by_bin_
        )
        if append:
            out_sample_residuals = np.concatenate([out_sample_residuals, residuals])
            for k, v in residuals_by_bin.items():
                if k in out_sample_residuals_by_bin:
                    out_sample_residuals_by_bin[k] = np.concatenate(
                        (out_sample_residuals_by_bin[k], v)
                    )
                else:
                    out_sample_residuals_by_bin[k] = v
        else:
            out_sample_residuals = residuals
            out_sample_residuals_by_bin = residuals_by_bin

        max_samples = 10_000 // self.binner.n_bins_
        rng = np.random.default_rng(seed=random_state)
        for k, v in out_sample_residuals_by_bin.items():
            if len(v) > max_samples:
                sample = rng.choice(a=v, size=max_samples, replace=False)
                out_sample_residuals_by_bin[k] = sample

        bin_keys = (
            []
            if self.binner_intervals_ is None
            else self.binner_intervals_.keys()
        )
        for k in bin_keys:
            if k not in out_sample_residuals_by_bin:
                out_sample_residuals_by_bin[k] = np.array([])

        empty_bins = [
            k for k, v in out_sample_residuals_by_bin.items() 
            if v.size == 0
        ]
        if empty_bins:
            warnings.warn(
                f"The following bins have no out of sample residuals: {empty_bins}. "
                f"No predicted values fall in the interval "
                f"{[self.binner_intervals_[bin] for bin in empty_bins]}. "
                f"Empty bins will be filled with a random sample of residuals.",
                ResidualsUsageWarning
            )
            empty_bin_size = min(max_samples, len(out_sample_residuals))
            for k in empty_bins:
                out_sample_residuals_by_bin[k] = rng.choice(
                    a       = out_sample_residuals,
                    size    = empty_bin_size,
                    replace = False
                )

        check_residuals_per_bin(
            n_residuals = len(out_sample_residuals),
            n_bins      = self.binner.n_bins_
        )

        if len(out_sample_residuals) > 10_000:
            out_sample_residuals = rng.choice(
                a       = out_sample_residuals, 
                size    = 10_000, 
                replace = False
            )

        self.out_sample_residuals_ = out_sample_residuals
        self.out_sample_residuals_by_bin_ = out_sample_residuals_by_bin

    def get_feature_importances(
        self, 
        step: int,
        sort_importance: bool = True
    ) -> pd.DataFrame:
        """
        Return feature importance of the model stored in the forecaster for a
        specific step. Since a separate model is created for each forecast time
        step, it is necessary to select the model from which retrieve information.
        Only valid when estimator stores internally the feature importances in
        the attribute `feature_importances_` or `coef_`. Otherwise, it returns  
        `None`.

        Parameters
        ----------
        step : int
            Model from which retrieve information (a separate model is created 
            for each forecast time step). First step is 1.
        sort_importance: bool, default True
            If `True`, sorts the feature importances in descending order.

        Returns
        -------
        feature_importances : pandas DataFrame
            Feature importances associated with each predictor.
        
        """

        if not isinstance(step, int):
            raise TypeError(f"`step` must be an integer. Got {type(step)}.")
        
        if not self.is_fitted:
            raise NotFittedError(
                "This forecaster is not fitted yet. Call `fit` with appropriate "
                "arguments before using `get_feature_importances()`."
            )

        if (step < 1) or (step > self.max_step):
            raise ValueError(
                f"The step must have a value from 1 to the maximum number of steps "
                f"({self.max_step}). Got {step}."
            )

        if isinstance(self.estimator, Pipeline):
            estimator = self.estimators_[step][-1]
        else:
            estimator = self.estimators_[step]

        if hasattr(estimator, 'feature_importances_'):
            feature_importances = estimator.feature_importances_
        elif hasattr(estimator, 'coef_'):
            feature_importances = estimator.coef_
        else:
            warnings.warn(
                f"Impossible to access feature importances for estimator of type "
                f"{type(estimator)}. This method is only valid when the "
                f"estimator stores internally the feature importances in the "
                f"attribute `feature_importances_` or `coef_`."
            )
            feature_importances = None

        if feature_importances is not None:
            feature_importances = pd.DataFrame({
                                      'feature': self.X_train_features_names_out_,
                                      'importance': feature_importances
                                  })
            if sort_importance:
                feature_importances = feature_importances.sort_values(
                                          by='importance', ascending=False
                                      )

        return feature_importances
