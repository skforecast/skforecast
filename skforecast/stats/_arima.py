################################################################################
#                                 ARIMA                                        #
#                                                                              #
# This work by skforecast team is licensed under the BSD 3-Clause License.     #
################################################################################


from __future__ import annotations
import warnings
import numpy as np
import pandas as pd
from contextlib import nullcontext
from sklearn.base import BaseEstimator, RegressorMixin

from .arima._arima_base import arima, add_drift_term
from .arima._auto_arima import auto_arima, forecast_arima
from .transformations import box_cox, inv_box_cox
from ._utils import check_is_fitted, check_memory_reduced, check_level
from ..exceptions import IgnoredArgumentWarning


def _check_orders(
    order: tuple | None,
    seasonal_order: tuple | None,
    m: int
) -> None:
    """
    Check that `order`, `seasonal_order` and `m` ask for a model that can be
    fitted as requested.

    A given model (`order` and `seasonal_order` as tuples) with a seasonal
    component needs a seasonal period: a non-zero `seasonal_order` with `m=1`
    raises an error, since a seasonal term of period 1 duplicates the
    non-seasonal one.

    The automatic selection chooses the orders of the whole model: it cannot
    keep a given order while it selects the other. It has two forms:
    `order=None` with `seasonal_order=(0, 0, 0)` and `m=1` (non-seasonal
    model) and `order=None` with `seasonal_order=None` (seasonal model when
    `m > 1`). Any other combination of None and a tuple raises an error instead
    of fitting a model that is not the one requested.

    Parameters
    ----------
    order : tuple, None
        The (p, d, q) order of the non-seasonal component.
    seasonal_order : tuple, None
        The (P, D, Q) order of the seasonal component.
    m : int
        Seasonal period.

    Returns
    -------
    None

    """

    if (
        order is not None
        and seasonal_order is not None
        and m == 1
        and tuple(seasonal_order) != (0, 0, 0)
    ):
        raise ValueError(
            f"`seasonal_order` = {tuple(seasonal_order)} needs a seasonal "
            f"period, but `m` = 1. Set `m` to the seasonal period of the data "
            f"(e.g. 12 for monthly data), or use `seasonal_order=(0, 0, 0)` "
            f"(the default) for a model without a seasonal component."
        )

    if (order is None) == (seasonal_order is None):
        return

    if order is not None:
        raise ValueError(
            f"`seasonal_order=None` selects the model automatically and "
            f"cannot keep `order` = {tuple(order)}. For a model without a "
            f"seasonal component, use `seasonal_order=(0, 0, 0)` (the "
            f"default). To select both orders automatically, set `order=None` "
            f"too."
        )

    if tuple(seasonal_order) != (0, 0, 0):
        raise ValueError(
            f"`order=None` cannot be combined with `seasonal_order` = "
            f"{tuple(seasonal_order)}. The automatic selection chooses both "
            f"orders and cannot keep a given `seasonal_order`. Set "
            f"`seasonal_order=None` to select both, or pass `order` as a tuple "
            f"to fit a given model."
        )

    if m > 1:
        raise ValueError(
            f"`order=None` with `seasonal_order` = (0, 0, 0) selects a "
            f"non-seasonal model, but `m` = {m} indicates seasonal data. Set "
            f"`seasonal_order=None` to select the seasonal order too, or "
            f"`m=1` for a non-seasonal model."
        )


class Arima(BaseEstimator, RegressorMixin):
    """
    Scikit-learn style wrapper for the ARIMA (AutoRegressive Integrated Moving Average)
    model and auto arima selection algorithm.


    This estimator treats a univariate time series as input. Call `fit(y)` with 
    a 1D array-like of observations in time order, then produce out-of-sample 
    forecasts via `predict(steps)` and prediction intervals via `predict_interval(steps, level=...)`. 
    In-sample diagnostics are available through `fitted_`, `residuals_()` and `summary()`.

    Parameters
    ----------
    order : tuple of int or None, default (1, 0, 0)
        The (p, d, q) order of the non-seasonal ARIMA model:
        - p: AR order (number of lag observations)
        - d: Degree of differencing (number of times to difference the series)
        - q: MA order (size of moving average window)
        If None, the model is selected automatically with auto_arima during
        fitting, in one of two forms: with `seasonal_order=(0, 0, 0)` and `m=1`
        (the defaults), a non-seasonal model; with `seasonal_order=None` and `m`
        set to the seasonal period, a seasonal model. Any other combination of
        None and a tuple raises a `ValueError`, since the selection cannot keep
        a given order. With `order` as a tuple, a seasonal model needs `m > 1`.
    seasonal_order : tuple of int or None, default (0, 0, 0)
        The (P, D, Q) order of the seasonal component:
        - P: Seasonal AR order
        - D: Seasonal differencing order
        - Q: Seasonal MA order
        If None, the seasonal order is selected automatically, together with
        `order`: it requires `order=None`. A value other than `(0, 0, 0)`
        requires `m > 1`; with `m=1` it raises a `ValueError`.
    m : int, default 1
        Seasonal period (e.g., 12 for monthly data with yearly seasonality, 
        4 for quarterly data). Set to 1 for non-seasonal models, which
        requires `seasonal_order=(0, 0, 0)` or, with automatic selection,
        `seasonal_order=None`.
    fit_intercept : bool, default True
        Whether to include a mean/intercept term in the model. Only applies 
        when there is no differencing (d=0 and D=0).
    enforce_stationarity : bool, default True
        Whether to transform parameters to ensure stationarity and invertibility 
        during optimization. If False, the optimizer works on the coefficients
        directly; the maximum likelihood methods still reject non-stationary
        AR coefficients, since the exact likelihood is not defined for them.
    method : str, default "CSS-ML"
        Estimation method. Options:
        - "CSS-ML": Conditional sum of squares for initial values, then maximum likelihood
        - "ML": Maximum likelihood only
        - "CSS": Conditional sum of squares only. It does not constrain the AR
          coefficients: if the estimates are not stationary, a warning is issued
          and the predictions are computed with a diffuse initial state.
    n_cond : int, optional
        Number of initial observations to use for conditional sum of squares. 
        If None, defaults to max(p + d*m + P*m, q + Q*m).
    optim_method : str, default "BFGS"
        Optimization method passed to scipy.optimize.minimize. Common options 
        include "BFGS", "L-BFGS-B", "Nelder-Mead", etc.
    optim_kwargs : dict or None, default {'maxiter': 1000}
        Additional options passed to the optimizer (e.g., maxiter, ftol).
    kappa : float, default 1e6
        Prior variance for diffuse states in the Kalman filter.
    include_drift : bool, default False
        Whether to include a linear drift term (a regressor equal to the time
        index 1, 2, ..., n) when the order is specified manually. It is only
        applied when `d + D <= 1`; with more differences a warning is issued
        and no drift is fitted. With `d + D = 1` it is equivalent to a
        constant in the differenced series. Ignored when the order is selected
        automatically (`order=None` or `seasonal_order=None`), where the drift
        is controlled by `allowdrift`.
    max_p : int, default 5
        Maximum AR order for automatic model selection.
    max_q : int, default 5
        Maximum MA order for automatic model selection.
    max_P : int, default 2
        Maximum seasonal AR order for automatic model selection.
    max_Q : int, default 2
        Maximum seasonal MA order for automatic model selection.
    max_order : int, default 5
        Maximum sum of p+q+P+Q for automatic model selection.
    max_d : int, default 2
        Maximum non-seasonal differencing order for automatic selection.
    max_D : int, default 1
        Maximum seasonal differencing order for automatic selection.
    start_p : int, default 2
        Starting AR order for stepwise search.
    start_q : int, default 2
        Starting MA order for stepwise search.
    start_P : int, default 1
        Starting seasonal AR order for stepwise search.
    start_Q : int, default 1
        Starting seasonal MA order for stepwise search.
    stationary : bool, default False
        Restrict automatic search to stationary models (d=D=0).
    seasonal : bool, default True
        Include seasonal components in automatic search.
    ic : str, default "aicc"
        Information criterion for automatic model selection: "aicc", "aic", or "bic".
    stepwise : bool, default True
        Use stepwise search (faster) or exhaustive grid search for automatic selection.
    nmodels : int, default 94
        Maximum number of models to try in stepwise search.
    trace : bool, default False
        Print progress during automatic model selection.
    approximation : bool or None, default None
        Whether to speed up the automatic search by fitting the candidate models
        with conditional sum of squares (CSS) instead of maximum likelihood. The
        selected model is then refitted with `method`, so only the search is
        approximated. If None, it is used when the series has more than 150
        observations or `m > 12`. It only takes effect with the default
        `method="CSS-ML"`: with `"ML"` or `"CSS"` all the candidates are fitted
        with that method.
    truncate : int or None, default None
        Truncate series to this length for approximation offset computation.
    test : str, default "kpss"
        Unit root test for automatic differencing determination: "kpss", "adf", or "pp".
    test_kwargs : dict or None, default None
        Additional arguments for unit root test.
    seasonal_test : str, default "seas"
        Seasonal test for automatic seasonal differencing: "seas", "ocsb", "hegy", or "ch".
    seasonal_test_kwargs : dict or None, default None
        Additional arguments for seasonal test.
    allowdrift : bool, default True
        Allow drift term in automatic selection when d+D=1.
    allowmean : bool, default True
        Allow mean term in automatic selection when d+D=0.
    lambda_bc : float, str, or None, default None
        Box-Cox transformation parameter, used with both manual and automatic
        order selection. The model is fitted on the transformed series and
        predictions and fitted values are back-transformed:
        - None: No transformation
        - "auto": Automatically select lambda using Guerrero's method
        - float: Use the specified lambda value (0 = log transform)
    biasadj : bool, default False
        Bias adjustment for Box-Cox back-transformation (produces mean forecasts instead of median).

    Attributes
    ----------
    order : tuple of int
        (p, d, q) non-seasonal ARIMA order stored on the estimator.
    seasonal_order : tuple of int
        (P, D, Q) seasonal ARIMA order stored on the estimator.
    m : int
        Seasonal period (e.g., 12 for monthly data).
    fit_intercept : bool
        Whether a mean/intercept term is included in the model.
    enforce_stationarity : bool
        Whether parameters are transformed to enforce stationarity/invertibility.
    method : str
        Estimation method (e.g., "CSS-ML", "ML", "CSS").
    n_cond : int or None
        Number of observations used for conditional sum of squares (if any).
    optim_method : str
        Optimization method passed to the optimizer (e.g., "BFGS").
    optim_kwargs : dict or None
        Additional optimizer options.
    kappa : float
        Prior variance for diffuse states in the Kalman filter.
    include_drift : bool
        Whether a linear drift term is included when the order is specified
        manually.
    max_p : int, default 5
        Maximum AR order for automatic model selection.
    max_q : int, default 5
        Maximum MA order for automatic model selection.
    max_P : int, default 2
        Maximum seasonal AR order for automatic model selection.
    max_Q : int, default 2
        Maximum seasonal MA order for automatic model selection.
    max_order : int, default 5
        Maximum sum of p+q+P+Q for automatic model selection.
    max_d : int, default 2
        Maximum non-seasonal differencing order for automatic selection.
    max_D : int, default 1
        Maximum seasonal differencing order for automatic selection.
    start_p : int, default 2
        Starting AR order for stepwise search.
    start_q : int, default 2
        Starting MA order for stepwise search.
    start_P : int, default 1
        Starting seasonal AR order for stepwise search.
    start_Q : int, default 1
        Starting seasonal MA order for stepwise search.
    stationary : bool, default False
        Restrict automatic search to stationary models (d=D=0).
    seasonal : bool, default True
        Include seasonal components in automatic search.
    ic : str, default "aicc"
        Information criterion for automatic model selection: "aicc", "aic", or "bic".
    stepwise : bool, default True
        Use stepwise search (faster) or exhaustive grid search for automatic selection.
    nmodels : int, default 94
        Maximum number of models to try in stepwise search.
    trace : bool, default False
        Print progress during automatic model selection.
    approximation : bool or None
        Whether the candidate models of the automatic search are fitted with
        CSS (only with `method="CSS-ML"`). If None, auto-determined based on
        data size.
    truncate : int or None, default None
        Truncate series to this length for approximation offset computation.
    test : str, default "kpss"
        Unit root test for automatic differencing determination: "kpss", "adf", or "pp".
    test_kwargs : dict or None, default None
        Additional arguments for unit root test.
    seasonal_test : str, default "seas"
        Seasonal test for automatic seasonal differencing: "seas", "ocsb", "hegy", or "ch".
    seasonal_test_kwargs : dict or None, default None
        Additional arguments for seasonal test.
    allowdrift : bool, default True
        Allow drift term in automatic selection when d+D=1.
    allowmean : bool, default True
        Allow mean term in automatic selection when d+D=0.
    lambda_bc : float, str, or None, default None
        Box-Cox transformation parameter:
        - None: No transformation
        - "auto": Automatically select lambda using Guerrero's method
        - float: Use the specified lambda value (0 = log transform)
    biasadj : bool, default False
        Bias adjustment for Box-Cox back-transformation (produces mean forecasts instead of median).
    model_ : dict
        Dictionary containing the fitted ARIMA model with keys:
        - 'y': Original training series
        - 'fitted': In-sample fitted values (Box-Cox scale when `lambda_bc` is used)
        - 'coef': Coefficient DataFrame
        - 'sigma2': Innovation variance, corrected for the degrees of freedom
        - 'sigma2_ml': Innovation variance without the correction
        - 'var_coef': Variance-covariance matrix
        - 'loglik': Log-likelihood
        - 'aic': Akaike Information Criterion
        - 'bic': Bayesian Information Criterion
        - 'arma': ARIMA specification [p, q, P, Q, m, d, D]
        - 'order_spec': SARIMAOrder dataclass with named fields
        - 'residuals': Model residuals
        - 'converged': Convergence status
        - 'model': State-space model dict
        - 'method': Estimation method string
    y_train_ : ndarray of shape (n_samples,)
        Original training series used for fitting.
    coef_ : ndarray
        Flattened array of fitted coefficients (AR, MA, exogenous, intercept if present).
    coef_names_ : list of str
        Names of coefficients in coef_.
    sigma2_ : float
        Innovation variance corrected for the degrees of freedom: the sum of
        squared innovations divided by the number of innovations minus the
        number of estimated coefficients. It is the variance used for the
        prediction intervals.
    loglik_ : float
        Log-likelihood of the fitted model.
    aic_ : float
        Akaike Information Criterion value.
    bic_ : float or None
        Bayesian Information Criterion value (may be `None` if not available).
    arma_ : list of int
        ARIMA specification: [p, q, P, Q, m, d, D].
    converged_ : bool
        Whether the optimization converged successfully.
    n_features_in_ : int
        Number of features in the target series (always 1, for sklearn compatibility).
    n_exog_names_in_ : list
        Names of exogenous features seen during fitting (None if no exog provided)
        or if exog was not a pandas DataFrame.
    n_exog_features_in_ : int
        Number of exogenous features seen during fitting (0 if no exog provided).
    fitted_values_ : ndarray of shape (n_samples,)
        In-sample one-step-ahead fitted values, on the original scale when
        `lambda_bc` is used. NaN for missing observations and for the first
        `d + D * m` observations, whose prediction is dominated by the diffuse
        initialization of the Kalman filter.
    in_sample_residuals_ : ndarray of shape (n_samples,)
        In-sample residuals (observed - fitted), on the original scale when
        `lambda_bc` is used. NaN where `fitted_values_` is NaN.
    var_coef_ : ndarray
        Variance-covariance matrix of coefficients.
    best_params_ : dict or None
        If auto arima was used, dictionary with 'order', 'seasonal_order', 'm',
        'fit_intercept', 'include_drift' and 'lambda_bc' (the Box-Cox lambda
        used, None if no transformation) of the selected best model, so that
        passing them to `set_params` fits the same model with a manual order.
        Otherwise None.
    is_auto : bool
        Flag indicating whether auto arima model selection is used.
    is_memory_reduced : bool
        Flag indicating whether reduce_memory() has been called.
    is_fitted : bool
        Flag indicating whether the estimator has been fitted.
    estimator_name_ : str
        String identifier of the fitted model configuration (e.g., "Arima(1,1,1)(0,0,0)[1]"). 
        This is updated after fitting to reflect the selected model.

    Notes
    -----
    The ARIMA model supports exogenous regressors which are incorporated 
    directly into the likelihood function, unlike the two-step approach used in 
    the ARAR model. This means the exogenous variables are modeled jointly with 
    the ARMA errors, providing a more integrated treatment.

    The model uses a state-space representation and the Kalman filter for 
    likelihood computation and forecasting, which allows handling of missing 
    values and provides efficient recursive prediction.

    The innovation variance `sigma2_` is corrected for the degrees of freedom,
    as in R's `forecast::Arima`: the sum of squared innovations is divided by
    the number of innovations minus the number of estimated coefficients. The
    maximum likelihood estimate, which divides by the number of innovations, is
    biased downwards and gives narrower prediction intervals in short series or
    in models with many coefficients. For this reason `sigma2_` is slightly
    larger than the variance reported by statsmodels' SARIMAX and by R's
    `stats::arima`. The log-likelihood and the information criteria are those
    of the maximum likelihood estimate, available in `model_['sigma2_ml']`.

    """

    def __init__(
        self,
        order: tuple[int, int, int] | None = (1, 0, 0),
        seasonal_order: tuple[int, int, int] | None = (0, 0, 0),
        m: int = 1,
        fit_intercept: bool = True,
        enforce_stationarity: bool = True,
        method: str = "CSS-ML",
        n_cond: int | None = None,
        optim_method: str = "BFGS",
        optim_kwargs: dict | None = None,
        kappa: float = 1e6,
        include_drift: bool = False,
        max_p: int = 5,
        max_q: int = 5,
        max_P: int = 2,
        max_Q: int = 2,
        max_order: int = 5,
        max_d: int = 2,
        max_D: int = 1,
        start_p: int = 2,
        start_q: int = 2,
        start_P: int = 1,
        start_Q: int = 1,
        stationary: bool = False,
        seasonal: bool = True,
        ic: str = "aicc",
        stepwise: bool = True,
        nmodels: int = 94,
        trace: bool = False,
        approximation: bool | None = None,
        truncate: int | None = None,
        test: str = "kpss",
        test_kwargs: dict | None = None,
        seasonal_test: str = "seas",
        seasonal_test_kwargs: dict | None = None,
        allowdrift: bool = True,
        allowmean: bool = True,
        lambda_bc: float | str | None = None,
        biasadj: bool = False,
    ):

        if order is not None and len(order) != 3:
            raise ValueError(
                f"`order` must be a tuple of length 3, got length {len(order)}"
            )
        if seasonal_order is not None and len(seasonal_order) != 3:
            raise ValueError(
                f"`seasonal_order` must be a tuple of length 3, got length {len(seasonal_order)}"
            )
        if not isinstance(m, int) or m < 1:
            raise ValueError("`m` must be a positive integer (seasonal period).")
        _check_orders(order=order, seasonal_order=seasonal_order, m=m)
        
        self.order                = order
        self.seasonal_order       = seasonal_order
        self.m                    = m
        self.fit_intercept        = fit_intercept
        self.enforce_stationarity = enforce_stationarity
        self.method               = method
        self.n_cond               = n_cond
        self.optim_method         = optim_method
        self.optim_kwargs         = optim_kwargs
        self.kappa                = kappa
        self.include_drift        = include_drift
        self.max_p                = max_p
        self.max_q                = max_q
        self.max_P                = max_P
        self.max_Q                = max_Q
        self.max_order            = max_order
        self.max_d                = max_d
        self.max_D                = max_D
        self.start_p              = start_p
        self.start_q              = start_q
        self.start_P              = start_P
        self.start_Q              = start_Q
        self.stationary           = stationary
        self.seasonal             = seasonal
        self.ic                   = ic
        self.stepwise             = stepwise
        self.nmodels              = nmodels
        self.trace                = trace
        self.approximation        = approximation
        self.truncate             = truncate
        self.test                 = test
        self.test_kwargs          = test_kwargs
        self.seasonal_test        = seasonal_test
        self.seasonal_test_kwargs = seasonal_test_kwargs
        self.allowdrift           = allowdrift
        self.allowmean            = allowmean
        self.lambda_bc            = lambda_bc
        self.biasadj              = biasadj       

        self.is_auto              = order is None or seasonal_order is None
        self.model_               = None
        self.y_train_             = None
        self.coef_                = None
        self.coef_names_          = None
        self.sigma2_              = None
        self.loglik_              = None
        self.aic_                 = None
        self.bic_                 = None
        self.arma_                = None
        self.converged_           = None
        self.fitted_values_       = None
        self.in_sample_residuals_ = None
        self.var_coef_            = None
        self.n_features_in_       = None
        self.n_exog_names_in_     = None
        self.n_exog_features_in_  = None
        self.is_memory_reduced    = False
        self.is_fitted            = False
        self.best_params_         = None

        if self.optim_kwargs is None:
            self.optim_kwargs = {'maxiter': 1000}

        if self.is_auto:
            estimator_name_ = "AutoArima()"
        else:
            p, d, q = self.order
            P, D, Q = self.seasonal_order
            if P == 0 and D == 0 and Q == 0:
                estimator_name_ = f"Arima({p},{d},{q})"
            else:
                estimator_name_ = f"Arima({p},{d},{q})({P},{D},{Q})[{self.m}]"

        self.estimator_name_ = estimator_name_
    
    def __repr__(self) -> str:
        """
        Information displayed when an Arima object is printed.
        """
        return self.estimator_name_

    def fit(
        self, 
        y: np.ndarray | pd.Series, 
        exog: np.ndarray | pd.Series | pd.DataFrame | None = None,
        suppress_warnings: bool = False
    ) -> "Arima":
        """
        Fit the ARIMA model to a univariate time series.

        If `order` or `seasonal_order` were not specified during initialization 
        (i.e., set to None), this method will automatically determine the best 
        model using auto arima with stepwise search.

        Parameters
        ----------
        y : pandas Series, numpy ndarray of shape (n_samples,)
            Time-ordered numeric sequence.
        exog : pandas Series, pandas DataFrame,  numpy ndarray of shape (n_samples, n_exog_features), default None
            Exogenous regressors to include in the model. These are incorporated 
            directly into the ARIMA likelihood function.
        suppress_warnings : bool, default False
            If True, suppress warnings during fitting (e.g., convergence warnings).

        Returns
        -------
        self : Arima
            Fitted estimator. After fitting with automatic model selection, the 
            selected `order` and `seasonal_order` are stored in the respective 
            attributes, and `estimator_selected_id_` is updated with the chosen model.

        """

        self.is_auto              = self.order is None or self.seasonal_order is None
        self.model_               = None
        self.y_train_             = None
        self.coef_                = None
        self.coef_names_          = None
        self.sigma2_              = None
        self.loglik_              = None
        self.aic_                 = None
        self.bic_                 = None
        self.arma_                = None
        self.converged_           = None
        self.fitted_values_       = None
        self.in_sample_residuals_ = None
        self.var_coef_            = None
        self.n_features_in_       = None
        self.n_exog_names_in_     = None
        self.n_exog_features_in_  = None
        self.is_memory_reduced    = False
        self.is_fitted            = False
        self.best_params_         = None
        
        if not isinstance(y, (np.ndarray, pd.Series)):
            raise TypeError("`y` must be a pandas Series or numpy array.")
        
        if not isinstance(exog, (type(None), pd.Series, pd.DataFrame, np.ndarray)):
            raise TypeError("`exog` must be a pandas Series, DataFrame, numpy array, or None.")
        
        y = np.asarray(y, dtype=float)
        if y.ndim == 2 and y.shape[1] == 1:
            y = y.ravel()
        elif y.ndim != 1:
            raise ValueError("`y` must be 1-dimensional.")
        
        exog_names_in_ = None
        if exog is not None:
            if isinstance(exog, pd.DataFrame):
                exog_names_in_ = list(exog.columns)
            exog = np.asarray(exog, dtype=float)
            if exog.ndim == 1:
                exog = exog.reshape(-1, 1)
            elif exog.ndim != 2:
                raise ValueError("`exog` must be 1- or 2-dimensional.")
            
            if len(exog) != len(y):
                raise ValueError(
                    f"Length of `exog` ({len(exog)}) does not match length of `y` ({len(y)})."
                )
        
        ctx = (warnings.catch_warnings() if suppress_warnings else nullcontext())
        with ctx:
            if suppress_warnings:
                warnings.simplefilter("ignore")
            
            if self.is_auto:
                # As in R's forecast::auto.arima, the default method lets the
                # search fit the candidates with CSS when the approximation is
                # active. The selected model is always refitted with CSS-ML.
                search_method = None if self.method == "CSS-ML" else self.method
                self.model_ = auto_arima(
                    y                  = y,
                    m                  = self.m,
                    d                  = self.order[1] if self.order is not None else None,
                    D                  = self.seasonal_order[1] if self.seasonal_order is not None else None,
                    max_p              = self.max_p,
                    max_q              = self.max_q,
                    max_P              = self.max_P,
                    max_Q              = self.max_Q,
                    max_order          = self.max_order,
                    max_d              = self.max_d,
                    max_D              = self.max_D,
                    start_p            = self.start_p,
                    start_q            = self.start_q,
                    start_P            = self.start_P,
                    start_Q            = self.start_Q,
                    stationary         = self.stationary,
                    seasonal           = self.seasonal,
                    ic                 = self.ic,
                    stepwise           = self.stepwise,
                    nmodels            = self.nmodels,
                    trace              = self.trace,
                    approximation      = self.approximation,
                    method             = search_method,
                    truncate           = self.truncate,
                    exog               = exog,
                    test               = self.test,
                    test_args          = self.test_kwargs,
                    seasonal_test      = self.seasonal_test,
                    seasonal_test_args = self.seasonal_test_kwargs,
                    allowdrift         = self.allowdrift,
                    allowmean          = self.allowmean,
                    lambda_bc          = self.lambda_bc,
                    biasadj            = self.biasadj,
                    kappa              = self.kappa
                )
                
                order_spec = self.model_['order_spec']
                best_model_order_ = (order_spec.p, order_spec.d, order_spec.q)
                best_seasonal_order_ = (order_spec.P, order_spec.D, order_spec.Q)
                coef_names = list(self.model_['coef'].columns)
                self.best_params_ = {
                    'order': best_model_order_,
                    'seasonal_order': best_seasonal_order_,
                    'm': self.m,
                    'fit_intercept': 'intercept' in coef_names,
                    'include_drift': 'drift' in coef_names,
                    'lambda_bc': self.model_.get('lambda')
                }
                
                # NOTE: Only needed to update `estimator_name_` when auto arima is used
                p, d, q = best_model_order_
                P, D, Q = best_seasonal_order_
                if P == 0 and D == 0 and Q == 0:
                    self.estimator_name_ = f"AutoArima({p},{d},{q})"
                else:
                    self.estimator_name_ = f"AutoArima({p},{d},{q})({P},{D},{Q})[{self.m}]"
                
            else:
                y_arima = y
                lambda_bc = None
                if self.lambda_bc is not None:
                    y_arima, lambda_bc = box_cox(y, self.m, self.lambda_bc)

                exog_arima = exog
                if self.include_drift:
                    if self.order[1] + self.seasonal_order[1] > 1:
                        warnings.warn(
                            "No drift term is fitted because the order of "
                            "differencing (d + D) is 2 or more.",
                            IgnoredArgumentWarning
                        )
                    else:
                        drift = np.arange(1, len(y) + 1, dtype=float)
                        exog_arima = add_drift_term(exog, drift, name='drift')

                self.model_ = arima(
                    x              = y_arima,
                    m              = self.m,
                    order          = self.order,
                    seasonal       = self.seasonal_order,
                    exog           = exog_arima,
                    fit_intercept   = self.fit_intercept,
                    enforce_stationarity = self.enforce_stationarity,
                    fixed          = None,
                    init           = None,
                    method         = self.method,
                    n_cond         = self.n_cond,
                    optim_method   = self.optim_method,
                    opt_options    = self.optim_kwargs,
                    kappa          = self.kappa
                )
                # Same keys as auto_arima: forecast_arima reverts the
                # transformation using them.
                self.model_['lambda'] = lambda_bc
                self.model_['biasadj'] = self.biasadj
                self.model_['y'] = y

        # With Box-Cox, the model is fitted on the transformed series. Fitted
        # values are back-transformed and residuals are computed on the
        # original scale (observed - fitted), as in Ets.
        fitted_values = np.asarray(self.model_['fitted'], dtype=float)
        in_sample_residuals = np.asarray(self.model_['residuals'], dtype=float)
        n_leading_nan = len(self.model_['y']) - len(fitted_values)
        if n_leading_nan > 0:
            # auto_arima drops leading missing values before fitting, align the
            # in-sample outputs with the training series.
            padding = np.full(n_leading_nan, np.nan)
            fitted_values = np.concatenate([padding, fitted_values])
            in_sample_residuals = np.concatenate([padding, in_sample_residuals])
        lambda_fitted = self.model_.get('lambda')
        if lambda_fitted is not None:
            fitted_values = inv_box_cox(
                fitted_values,
                lambda_fitted,
                biasadj = self.biasadj,
                fvar    = self.model_['sigma2'] if self.biasadj else None
            )
            in_sample_residuals = self.model_['y'] - fitted_values

        self.y_train_             = self.model_['y']
        self.coef_                = self.model_['coef'].to_numpy().ravel()
        self.coef_names_          = list(self.model_['coef'].columns)
        self.sigma2_              = self.model_['sigma2']
        self.loglik_              = self.model_['loglik']
        self.aic_                 = self.model_['aic']
        self.bic_                 = self.model_['bic']
        self.order_spec_          = self.model_['order_spec']
        self.arma_                = self.order_spec_.to_arma_list()
        self.converged_           = self.model_['converged']
        self.fitted_values_       = fitted_values
        self.in_sample_residuals_ = in_sample_residuals
        self.var_coef_            = self.model_['var_coef']
        self.n_exog_names_in_     = exog_names_in_
        self.n_exog_features_in_  = exog.shape[1] if exog is not None else 0
        self.n_features_in_       = 1
        self.is_memory_reduced    = False
        self.is_fitted            = True

        if exog_names_in_ is not None:
            n_exog = len(exog_names_in_)
            self.coef_names_ = self.coef_names_[:-n_exog] + exog_names_in_
        
        return self

    @check_is_fitted
    def predict(
        self, 
        steps: int, 
        exog: np.ndarray | pd.Series | pd.DataFrame | None = None
    ) -> np.ndarray:
        """
        Generate mean forecasts steps ahead.

        Parameters
        ----------
        steps : int
            Forecast horizon (must be > 0).
        exog : ndarray, Series or DataFrame of shape (steps, n_exog_features), default None
            Exogenous regressors for the forecast period. Must have the same 
            number of features as used during fitting.

        Returns
        -------
        predictions : ndarray of shape (steps,)
            Point forecasts for steps 1..steps.

        Raises
        ------
        ValueError
            If model hasn't been fitted, steps <= 0, or exog shape is incorrect.
        
        """
        
        if not isinstance(steps, (int, np.integer)) or steps <= 0:
            raise ValueError("`steps` must be a positive integer.")
        
        if exog is not None:
            exog = np.asarray(exog, dtype=float)
            if exog.ndim == 1:
                exog = exog.reshape(-1, 1)
            elif exog.ndim != 2:
                raise ValueError("`exog` must be 1- or 2-dimensional.")
            
            if len(exog) != steps:
                raise ValueError(
                    f"Length of `exog` ({len(exog)}) must match `steps` ({steps})."
                )
            
            if exog.shape[1] != self.n_exog_features_in_:
                raise ValueError(
                    f"Number of exogenous features ({exog.shape[1]}) does not match "
                    f"the number used during fitting ({self.n_exog_features_in_})."
                )
        elif self.n_exog_features_in_ > 0:
            raise ValueError(
                f"Model was fitted with {self.n_exog_features_in_} exogenous features, "
                f"but `exog` was not provided for prediction."
            )
        
        # NOTE: forecast_arima is used for both manual and automatic models
        # because it adds the future drift term and reverts the Box-Cox
        # transformation when the fitted model includes them. The fitted model
        # determines this, not the current parameters.
        predictions = forecast_arima(
            model   = self.model_,
            h       = steps,
            exog    = exog,
            level   = []
        )['mean']
        
        return predictions

    @check_is_fitted
    def predict_interval(
        self,
        steps: int = 1,
        level: list[float] | tuple[float, ...] | None = None,
        alpha: float | None = None,
        as_frame: bool = True,
        exog: np.ndarray | pd.Series | pd.DataFrame | None = None
    ) -> np.ndarray | pd.DataFrame:
        """
        Forecast with prediction intervals.

        Parameters
        ----------
        steps : int, default 1
            Forecast horizon.
        level : list or tuple of float, default None
            Confidence levels expressed as coverage proportions in the (0, 1]
            range (e.g., 0.8 for 80% intervals). If None and `alpha` is None,
            defaults to (0.8, 0.95). Cannot be specified together with `alpha`.
        alpha : float, default None
            The significance level for the prediction interval. 
            If specified, the confidence interval will be (1 - alpha) * 100%.
            For example, alpha=0.05 gives 95% intervals.
            Cannot be specified together with `level`.
        as_frame : bool, default True
            If True, return a tidy DataFrame with columns 'mean', 'lower_<L>',
            'upper_<L>' for each level L. If False, return a NumPy ndarray.
        exog : ndarray, Series or DataFrame of shape (steps, n_exog_features), default None
            Exogenous regressors for the forecast period.

        Returns
        -------
        predictions : numpy ndarray, pandas DataFrame
            If as_frame=True, pandas DataFrame with columns 'mean', 'lower_<L>',
            'upper_<L>' for each level L. If as_frame=False, numpy ndarray.

        Raises
        ------
        ValueError
            If model hasn't been fitted, steps <= 0, or exog shape is incorrect.

        Notes
        -----
        Prediction intervals are computed using the standard errors from the 
        Kalman filter and assuming normally distributed innovations. They account
        for the forecast uncertainty given the estimated parameters, but not for
        the uncertainty in the parameter estimates, as in R's `forecast::Arima`
        and statsmodels SARIMAX. The innovation variance is corrected for the
        degrees of freedom (see `sigma2_`). When `lambda_bc` is used, the bounds
        are back-transformed from the Box-Cox scale.

        """
        
        if not isinstance(steps, (int, np.integer)) or steps <= 0:
            raise ValueError("`steps` must be a positive integer.")
        
        if level is not None and alpha is not None:
            raise ValueError(
                "Cannot specify both `level` and `alpha`. Use one or the other."
            )
        
        if alpha is not None:
            if not 0 < alpha < 1:
                raise ValueError("`alpha` must be between 0 and 1.")
            level = [1 - alpha]
        elif level is None:
            level = (0.8, 0.95)
        
        level = check_level(level)
        
        if exog is not None:
            exog = np.asarray(exog, dtype=float)
            if exog.ndim == 1:
                exog = exog.reshape(-1, 1)
            elif exog.ndim != 2:
                raise ValueError("`exog` must be 1- or 2-dimensional.")
            
            if len(exog) != steps:
                raise ValueError(
                    f"Length of `exog` ({len(exog)}) must match `steps` ({steps})."
                )
            
            if exog.shape[1] != self.n_exog_features_in_:
                raise ValueError(
                    f"Number of exogenous features ({exog.shape[1]}) does not match "
                    f"the number used during fitting ({self.n_exog_features_in_})."
                )
        elif self.n_exog_features_in_ > 0:
            raise ValueError(
                f"Model was fitted with {self.n_exog_features_in_} exogenous features, "
                f"but `exog` was not provided for prediction."
            )
        
        raw_preds = forecast_arima(
            model   = self.model_,
            h       = steps,
            exog    = exog,
            level   = level
        )

        levels = [lvl / 100 for lvl in raw_preds['level']]
        n_levels = len(levels)
        predictions = np.empty((steps, 1 + 2 * n_levels), dtype=float)
        predictions[:, 0] = raw_preds['mean']
        predictions[:, 1::2] = raw_preds['lower']
        predictions[:, 2::2] = raw_preds['upper']

        if as_frame:
            col_names = ["mean"]
            for level in levels:
                col_names.append(f"lower_{level}")
                col_names.append(f"upper_{level}")
            
            predictions = pd.DataFrame(
                data    = predictions,
                columns = col_names,
                index   = pd.RangeIndex(1, steps + 1, name="step")
            )

        return predictions

    @check_is_fitted
    def get_residuals(self) -> np.ndarray:
        """
        Get in-sample residuals (observed - fitted) from the ARIMA model.

        Returns
        -------
        residuals : ndarray of shape (n_samples,)
            In-sample residuals, on the original scale when `lambda_bc` is
            used. NaN for missing observations and for the first `d + D * m`
            observations (diffuse initialization).

        Raises
        ------
        NotFittedError
            If the model has not been fitted.
        RuntimeError
            If reduce_memory() has been called (residuals are no longer available).
        
        """

        check_memory_reduced(self, method_name='get_residuals')
        return self.in_sample_residuals_

    @check_is_fitted
    def get_fitted_values(self) -> np.ndarray:
        """
        Get in-sample fitted values from the ARIMA model.

        Returns
        -------
        fitted : ndarray of shape (n_samples,)
            In-sample fitted values, on the original scale when `lambda_bc` is
            used. NaN for missing observations and for the first `d + D * m`
            observations (diffuse initialization).

        Raises
        ------
        NotFittedError
            If the model has not been fitted.
        RuntimeError
            If reduce_memory() has been called (fitted values are no longer available).
        
        """
        
        check_memory_reduced(self, method_name='get_fitted_values')
        return self.fitted_values_

    @check_is_fitted
    def get_feature_importances(self) -> pd.DataFrame:
        """Get feature importances for Arima model."""
        importances = pd.DataFrame({
            'feature': self.coef_names_,
            'importance': self.coef_
        })
        return importances
    
    @check_is_fitted
    def get_score(self, y: None = None) -> float:
        """
        Compute R^2 score using in-sample fitted values.

        Parameters
        ----------
        y : ignored
            Present for API compatibility with sklearn.

        Returns
        -------
        score : float
            Coefficient of determination (R^2).
        
        """
        
        check_memory_reduced(self, method_name='get_score')
        
        y = self.y_train_
        fitted = self.fitted_values_
        
        # Handle NaN values if any
        mask = ~(np.isnan(y) | np.isnan(fitted))
        if mask.sum() < 2:
            return np.nan
        
        ss_res = np.sum((y[mask] - fitted[mask]) ** 2)
        ss_tot = np.sum((y[mask] - y[mask].mean()) ** 2) + np.finfo(float).eps
        
        return 1.0 - ss_res / ss_tot

    @check_is_fitted
    def get_info_criteria(self, criteria: str = 'aic') -> float:
        """
        Get the selected information criterion.

        Parameters
        ----------
        criteria : str, default 'aic'
            The information criterion to retrieve. Valid options are 
            {'aic', 'bic'}.

        Returns
        -------
        metric : float
            The value of the selected information criterion.
        
        """
        
        if criteria not in ['aic', 'bic']:
            raise ValueError(
                f"Invalid value for `criteria`: '{criteria}'. "
                f"Valid options are 'aic' and 'bic'."
            )
        
        if criteria == 'aic':
            value = self.aic_
        elif criteria == 'bic':
            # NOTE: BIC may be not available. This may occur when the model did
            # not converge or other estimation issues.
            value = self.bic_ if self.bic_ is not None else np.nan

        return value

    def get_params(self, deep: bool = True) -> dict:
        """
        Get parameters for this estimator.

        Parameters
        ----------
        deep : bool, default True
            If True, will return the parameters for this estimator and
            contained subobjects that are estimators.

        Returns
        -------
        params : dict
            Parameter names mapped to their values.
        """
        return {
            "order": self.order,
            "seasonal_order": self.seasonal_order,
            "m": self.m,
            "fit_intercept": self.fit_intercept,
            "enforce_stationarity": self.enforce_stationarity,
            "method": self.method,
            "n_cond": self.n_cond,
            "optim_method": self.optim_method,
            "optim_kwargs": self.optim_kwargs,
            "kappa": self.kappa,
            "include_drift": self.include_drift,
            "max_p": self.max_p,
            "max_q": self.max_q,
            "max_P": self.max_P,
            "max_Q": self.max_Q,
            "max_order": self.max_order,
            "max_d": self.max_d,
            "max_D": self.max_D,
            "start_p": self.start_p,
            "start_q": self.start_q,
            "start_P": self.start_P,
            "start_Q": self.start_Q,
            "stationary": self.stationary,
            "seasonal": self.seasonal,
            "ic": self.ic,
            "stepwise": self.stepwise,
            "nmodels": self.nmodels,
            "trace": self.trace,
            "approximation": self.approximation,
            "truncate": self.truncate,
            "test": self.test,
            "test_kwargs": self.test_kwargs,
            "seasonal_test": self.seasonal_test,
            "seasonal_test_kwargs": self.seasonal_test_kwargs,
            "allowdrift": self.allowdrift,
            "allowmean": self.allowmean,
            "lambda_bc": self.lambda_bc,
            "biasadj": self.biasadj,
        }
    
    def set_params(self, **params) -> "Arima":
        """
        Set the parameters of this estimator and reset the fitted state.
        
        This method resets the estimator to its unfitted state whenever parameters
        are changed, requiring the model to be refitted before making predictions.

        Parameters
        ----------
        **params : dict
            Estimator parameters. Valid parameter keys are the arguments of
            `__init__` (the keys returned by `get_params`).

        Returns
        -------
        self : Arima
            The estimator with updated parameters and reset state.
            
        Raises
        ------
        ValueError
            If any parameter key is invalid, or if the resulting `order`,
            `seasonal_order` and `m` do not ask for a model that can be fitted
            (see the class parameters).
        
        """

        valid_params = set(self.get_params())
        for key in params.keys():
            if key not in valid_params:
                raise ValueError(
                    f"Invalid parameter '{key}'. Valid parameters are: {valid_params}"
                )

        _check_orders(
            order          = params.get('order', self.order),
            seasonal_order = params.get('seasonal_order', self.seasonal_order),
            m              = params.get('m', self.m)
        )

        for key, value in params.items():
            setattr(self, key, value)

        self.is_auto = self.order is None or self.seasonal_order is None
        if self.is_auto:
            estimator_name_ = "AutoArima()"
        else:
            p, d, q = self.order
            P, D, Q = self.seasonal_order
            if P == 0 and D == 0 and Q == 0:
                estimator_name_ = f"Arima({p},{d},{q})"
            else:
                estimator_name_ = f"Arima({p},{d},{q})({P},{D},{Q})[{self.m}]"

        self.estimator_name_ = estimator_name_

        fitted_attrs = [
            'model_', 'y_train_', 'coef_', 'coef_names_', 'sigma2_', 'loglik_',
            'aic_', 'bic_', 'arma_', 'converged_', 'fitted_values_', 'in_sample_residuals_',
            'var_coef_', 'n_features_in_', 'n_exog_features_in_', 'n_exog_names_in_'
        ]
        for attr in fitted_attrs:
            setattr(self, attr, None)
        
        self.is_memory_reduced = False
        self.is_fitted = False
        
        return self

    @check_is_fitted
    def summary(self) -> None:
        """
        Print a summary of the fitted ARIMA model.
        Includes model specification, coefficients, fit statistics, and residual diagnostics.
        If reduce_memory() has been called, summary information will be limited.
        """
                
        print("ARIMA Model Summary")
        print("=" * 60)
        print(f"Model     : {self.estimator_name_}")
        print(f"Method    : {self.model_['method']}")
        print(f"Converged : {self.converged_}")
        print()
        
        print("Coefficients:")
        print("-" * 60)
        for i, name in enumerate(self.coef_names_):
            # Extract standard error from variance-covariance matrix
            if self.var_coef_ is not None and i < self.var_coef_.shape[0] and i < self.var_coef_.shape[1]:
                se = np.sqrt(self.var_coef_[i, i])
                t_stat = self.coef_[i] / se if se > 0 else np.nan
                print(f"  {name:15s}: {self.coef_[i]:10.4f}  (SE: {se:8.4f}, t: {t_stat:8.2f})")
            else:
                print(f"  {name:15s}: {self.coef_[i]:10.4f}")
        print()
        
        print("Model fit statistics:")
        print(f"  sigma^2:             {self.sigma2_:.6f}")
        print(f"  Log-likelihood:      {self.loglik_:.2f}")
        print(f"  AIC:                 {self.aic_:.2f}")
        if self.bic_ is not None:
            print(f"  BIC:                 {self.bic_:.2f}")
        else:
            print(f"  BIC:                 N/A")
        print()
        
        if not self.is_memory_reduced:
            print("Residual statistics:")
            print(f"  Mean:                {np.nanmean(self.in_sample_residuals_):.6f}")
            print(f"  Std Dev:             {np.nanstd(self.in_sample_residuals_, ddof=1):.6f}")
            print(f"  MAE:                 {np.nanmean(np.abs(self.in_sample_residuals_)):.6f}")
            print(f"  RMSE:                {np.sqrt(np.nanmean(self.in_sample_residuals_**2)):.6f}")
            print()
            
            print("Time Series Summary Statistics:")
            print(f"Number of observations: {len(self.y_train_)}")
            print(f"  Mean:                 {np.mean(self.y_train_):.4f}")
            print(f"  Std Dev:              {np.std(self.y_train_, ddof=1):.4f}")
            print(f"  Min:                  {np.min(self.y_train_):.4f}")
            print(f"  25%:                  {np.percentile(self.y_train_, 25):.4f}")
            print(f"  Median:               {np.median(self.y_train_):.4f}")
            print(f"  75%:                  {np.percentile(self.y_train_, 75):.4f}")
            print(f"  Max:                  {np.max(self.y_train_):.4f}")

    @check_is_fitted
    def reduce_memory(self) -> "Arima":
        """
        Free memory by deleting large attributes after fitting.

        This method removes fitted values, residuals, and other intermediate 
        results that are not strictly necessary for prediction. After calling 
        this method, certain diagnostic functions (like get_residuals(), 
        get_fitted_values(), summary()) will no longer work, but prediction 
        methods will continue to function.

        Call this method only if you need to reduce memory usage and don't 
        need access to diagnostic information.

        Returns
        -------
        self : Arima
            The estimator with reduced memory footprint.

        """
        
        attrs_to_delete = ['y_train_', 'fitted_values_', 'in_sample_residuals_']
        
        for attr in attrs_to_delete:
            if hasattr(self, attr):
                delattr(self, attr)
        
        self.is_memory_reduced = True
        
        warnings.warn(
            "Memory reduced. Diagnostic methods (get_residuals, get_fitted_values, "
            "summary, get_score) are no longer available. Prediction methods remain functional.",
            UserWarning
        )
        
        return self
