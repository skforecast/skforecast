# Unit test random_search_forecaster_multiseries
# ==============================================================================
import re
import warnings
import pytest
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from skforecast.recursive import ForecasterRecursive, ForecasterRecursiveMultiSeries
from skforecast.direct import ForecasterDirectMultiVariate
from skforecast.model_selection import random_search_forecaster_multiseries
from skforecast.model_selection._split import TimeSeriesFold

# Fixtures
from ..fixtures_model_selection_multiseries import (
    series_wide_range,
    series_dict_dt
)

from tqdm import tqdm
from functools import partialmethod
tqdm.__init__ = partialmethod(tqdm.__init__, disable=True)  # hide progress bar


def test_random_search_forecaster_multiseries_TypeError_when_forecaster_not_accepted():
    """
    Test TypeError is raised before the search when the forecaster is not
    accepted by random_search_forecaster_multiseries, naming the function to
    use. Before, the error of each candidate was skipped and the results were
    empty.
    """
    forecaster = ForecasterRecursive(estimator=Ridge(), lags=3)
    cv = TimeSeriesFold(steps=3, initial_train_size=len(series_wide_range) - 12)

    err_msg = re.escape(
        "`random_search_forecaster_multiseries` does not accept a "
        "`ForecasterRecursive`. Use `random_search_forecaster` instead."
    )
    with pytest.raises(TypeError, match=err_msg):
        random_search_forecaster_multiseries(
            forecaster          = forecaster,
            series              = series_wide_range,
            cv                  = cv,
            param_distributions = {'alpha': [0.1, 1]},
            metric              = 'mean_absolute_error'
        )


def test_output_random_search_forecaster_multiseries_ForecasterRecursiveMultiSeries_with_mocked():
    """
    Test output of random_search_forecaster_multiseries in ForecasterRecursiveMultiSeries 
    with mocked (mocked done in Skforecast v0.5.0)
    """
    forecaster = ForecasterRecursiveMultiSeries(
                     estimator          = Ridge(random_state=123),
                     lags               = 2, 
                     encoding           = 'onehot',
                     transformer_series = None
                 )
    cv = TimeSeriesFold(
            initial_train_size = len(series_dict_dt['l1']) - 12,
            steps              = 3,
            refit              = False,
            fixed_train_size   = False
         )
    lags_grid = [2, 4]
    param_distributions = {'alpha': np.logspace(-5, 3, 10)}
    n_iter = 3

    results = random_search_forecaster_multiseries(
                  forecaster          = forecaster,
                  series              = series_dict_dt,
                  param_distributions = param_distributions,
                  cv                  = cv,
                  metric              = 'mean_absolute_error',
                  aggregate_metric    = 'weighted_average',
                  levels              = None,
                  exog                = None,
                  lags_grid           = lags_grid,
                  n_iter              = n_iter,
                  return_best         = False,
                  verbose             = False
              )
    
    expected_results = pd.DataFrame(
        {
            "levels": [
                ["l1", "l2"],
                ["l1", "l2"],
                ["l1", "l2"],
                ["l1", "l2"],
                ["l1", "l2"],
                ["l1", "l2"],
            ],
            "lags": [[1, 2, 3, 4], [1, 2, 3, 4], [1, 2, 3, 4], [1, 2], [1, 2], [1, 2]],
            "lags_label": [
                [1, 2, 3, 4],
                [1, 2, 3, 4],
                [1, 2, 3, 4],
                [1, 2],
                [1, 2],
                [1, 2],
            ],
            "params": [
                {"alpha": 1e-05},
                {"alpha": 0.03593813663804626},
                {"alpha": 16.681005372000556},
                {"alpha": 16.681005372000556},
                {"alpha": 0.03593813663804626},
                {"alpha": 1e-05},
            ],
            "mean_absolute_error__weighted_average": np.array(
                [
                    0.20967967565103562,
                    0.20968441516920436,
                    0.20988932397621246,
                    0.2104645379335131,
                    0.2107874324738886,
                    0.2107879393001434,
                ]
            ),
            "n_evaluated": [24] * 6,
            "alpha": np.array(
                [
                    1e-05,
                    0.03593813663804626,
                    16.681005372000556,
                    16.681005372000556,
                    0.03593813663804626,
                    1e-05,
                ]
            ),
        },
        index=pd.Index([0, 1, 2, 3, 4, 5], dtype="int64"),
    )

    pd.testing.assert_frame_equal(results, expected_results)


def test_output_random_search_forecaster_multiseries_ForecasterDirectMultiVariate_with_mocked():
    """
    Test output of random_search_forecaster_multiseries in ForecasterDirectMultiVariate 
    with mocked (mocked done in Skforecast v0.6.0)
    """
    forecaster = ForecasterDirectMultiVariate(
                     estimator          = Ridge(random_state=123),
                     level              = 'l1',
                     lags               = 2,
                     steps              = 3, 
                     transformer_series = None
                 )

    cv = TimeSeriesFold(
            initial_train_size = len(series_wide_range) - 12,
            steps              = 3,
            refit              = False,
            fixed_train_size   = False
         )
    lags_grid = [2, 4]
    param_distributions = {'alpha': np.logspace(-5, 3, 10)}
    n_iter = 3

    results = random_search_forecaster_multiseries(
                  forecaster          = forecaster,
                  series              = series_wide_range,
                  param_distributions = param_distributions,
                  cv                  = cv,
                  metric              = 'mean_absolute_error',
                  aggregate_metric    = 'weighted_average',
                  levels              = None,
                  exog                = None,
                  lags_grid           = lags_grid,
                  n_iter              = n_iter,
                  return_best         = False,
                  verbose             = True
              )
    
    expected_results = pd.DataFrame(
        {
            "levels": [["l1"], ["l1"], ["l1"], ["l1"], ["l1"], ["l1"]],
            "lags": [[1, 2], [1, 2], [1, 2], [1, 2, 3, 4], [1, 2, 3, 4], [1, 2, 3, 4]],
            "lags_label": [
                [1, 2],
                [1, 2],
                [1, 2],
                [1, 2, 3, 4],
                [1, 2, 3, 4],
                [1, 2, 3, 4],
            ],
            "params": [
                {"alpha": 1e-05},
                {"alpha": 0.03593813663804626},
                {"alpha": 16.681005372000556},
                {"alpha": 16.681005372000556},
                {"alpha": 0.03593813663804626},
                {"alpha": 1e-05},
            ],
            "mean_absolute_error": np.array(
                [0.20107097, 0.20135665, 0.20991177, 0.21121154, 0.22640335, 0.22645387]
            ),
            "n_evaluated": [12] * 6,
            "alpha": np.array(
                [
                    1.00000000e-05,
                    3.59381366e-02,
                    1.66810054e01,
                    1.66810054e01,
                    3.59381366e-02,
                    1.00000000e-05,
                ]
            ),
        },
        index=pd.Index([0, 1, 2, 3, 4, 5], dtype="int64"),
    )

    pd.testing.assert_frame_equal(results, expected_results)


def test_random_search_forecaster_multiseries_maximizes_metric_when_greater_is_better():
    """
    Test that, with a metric in which greater values are better (`r2_score`),
    the results are sorted in descending order by the aggregated metric and
    `return_best` refits the forecaster with the best candidate.
    """
    forecaster = ForecasterRecursiveMultiSeries(
        estimator=Ridge(random_state=123), lags=2
    )
    cv = TimeSeriesFold(
        steps=3, initial_train_size=len(series_wide_range) - 12, refit=False
    )
    results = random_search_forecaster_multiseries(
        forecaster=forecaster,
        series=series_wide_range,
        cv=cv,
        param_distributions={"alpha": [0.01, 1, 100]},
        metric=r2_score,
        aggregate_metric="average",
        n_iter=3,
        random_state=123,
        return_best=True,
    )

    assert results["r2_score__average"].nunique() > 1
    assert results["r2_score__average"].is_monotonic_decreasing
    assert forecaster.estimator.alpha == results.loc[0, "alpha"]


def test_random_search_forecaster_multiseries_UserWarning_when_space_smaller_than_n_iter():
    """
    Test that, when the total space of parameters is smaller than `n_iter`,
    a single UserWarning refers to `grid_search_forecaster_multiseries`, not to
    scikit-learn's `GridSearchCV`, and every combination is evaluated for each
    value of `lags_grid`.
    """
    forecaster = ForecasterRecursiveMultiSeries(
                     estimator          = Ridge(random_state=123),
                     lags               = 2,
                     transformer_series = None
                 )
    cv = TimeSeriesFold(
            initial_train_size = len(series_dict_dt['l1']) - 12,
            steps              = 3,
            refit              = False
         )

    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        results = random_search_forecaster_multiseries(
                      forecaster          = forecaster,
                      series              = series_dict_dt,
                      param_distributions = {'alpha': [0.1, 1.0]},
                      cv                  = cv,
                      metric              = 'mean_absolute_error',
                      lags_grid           = [2, 4],
                      n_iter              = 5,
                      return_best         = False,
                      verbose             = False
                  )

    assert len(results) == 4
    messages = [str(w.message) for w in record if w.category is UserWarning]
    assert messages == [
        "The total space of parameters (2) is smaller than `n_iter` (5), so the "
        "search evaluates the 2 combinations for each value of `lags_grid`. For "
        "an exhaustive search, use `grid_search_forecaster_multiseries`."
    ]
