# Unit test random_search_forecaster
# ==============================================================================
import re
import pytest
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from skforecast.recursive import ForecasterRecursive, ForecasterRecursiveMultiSeries
from skforecast.model_selection._search import random_search_forecaster
from skforecast.model_selection._split import TimeSeriesFold

# Fixtures
from ..fixtures_model_selection import y

from tqdm import tqdm
from functools import partialmethod
tqdm.__init__ = partialmethod(tqdm.__init__, disable=True)  # hide progress bar


def test_random_search_forecaster_TypeError_when_forecaster_not_accepted():
    """
    Test TypeError is raised before the search when the forecaster is not
    accepted by random_search_forecaster, naming the function to use. Before,
    the error of each candidate was skipped and the results were empty.
    """
    forecaster = ForecasterRecursiveMultiSeries(estimator=Ridge(), lags=3)
    cv = TimeSeriesFold(steps=3, initial_train_size=len(y) - 12)

    err_msg = re.escape(
        "`random_search_forecaster` does not accept a "
        "`ForecasterRecursiveMultiSeries`. Use "
        "`random_search_forecaster_multiseries` instead."
    )
    with pytest.raises(TypeError, match=err_msg):
        random_search_forecaster(
            forecaster          = forecaster,
            y                   = y,
            cv                  = cv,
            param_distributions = {'alpha': [0.1, 1]},
            metric              = 'mean_absolute_error'
        )


def test_output_random_search_forecaster_ForecasterRecursive_with_mocked():
    """
    Test output of random_search_forecaster in ForecasterRecursive with mocked
    (mocked done in Skforecast v0.4.3)
    """
    forecaster = ForecasterRecursive(
                    estimator = Ridge(random_state=123),
                    lags      = 2
                 )
    n_validation = 12
    y_train = y[:-n_validation]
    lags_grid = [2, 4]
    param_distributions = {'alpha': np.logspace(-5, 3, 10)}
    n_iter = 3
    cv = TimeSeriesFold(
            steps                 = 3,
            initial_train_size    = len(y_train),
            window_size           = None,
            refit                 = False,
            fixed_train_size      = False,
            gap                   = 0,
            skip_folds            = None,
            allow_incomplete_fold = True,
            return_all_indexes    = False
         )

    results = random_search_forecaster(
                  forecaster           = forecaster,
                  y                    = y,
                  cv                   = cv,
                  lags_grid            = lags_grid,
                  param_distributions  = param_distributions,
                  metric               = 'mean_squared_error',
                  n_iter               = n_iter,
                  random_state         = 123,
                  return_best          = False,
                  verbose              = False
              )

    expected_results = pd.DataFrame(
        {
            "lags": [[1, 2], [1, 2], [1, 2, 3, 4], [1, 2, 3, 4], [1, 2, 3, 4], [1, 2]],
            "lags_label": [
                [1, 2],
                [1, 2],
                [1, 2, 3, 4],
                [1, 2, 3, 4],
                [1, 2, 3, 4],
                [1, 2],
            ],
            "params": [
                {"alpha": 1e-05},
                {"alpha": 0.03593813663804626},
                {"alpha": 1e-05},
                {"alpha": 0.03593813663804626},
                {"alpha": 16.681005372000556},
                {"alpha": 16.681005372000556},
            ],
            "mean_squared_error": np.array(
                [0.06460234, 0.06475887, 0.06776596, 0.06786132, 0.0713478, 0.07161]
            ),
            "alpha": np.array(
                [
                    1.00000000e-05,
                    3.59381366e-02,
                    1.00000000e-05,
                    3.59381366e-02,
                    1.66810054e01,
                    1.66810054e01,
                ]
            ),
        },
        index=pd.Index([0, 1, 2, 3, 4, 5], dtype="int64"),
    )

    expected_results.insert(4, 'n_evaluated', [12] * 6)
    pd.testing.assert_frame_equal(results, expected_results)


def test_random_search_forecaster_maximizes_metric_when_greater_is_better():
    """
    Test that, with a metric in which greater values are better (`r2_score`),
    the results are sorted in descending order and `return_best` refits the
    forecaster with the candidate with the greatest value.
    """
    forecaster = ForecasterRecursive(estimator=Ridge(random_state=123), lags=2)
    cv = TimeSeriesFold(steps=3, initial_train_size=len(y) - 12, refit=False)
    results = random_search_forecaster(
        forecaster=forecaster,
        y=y,
        cv=cv,
        param_distributions={"alpha": [0.01, 1, 100]},
        lags_grid=[2, 4],
        metric=r2_score,
        n_iter=3,
        random_state=123,
        return_best=True,
    )

    assert results["r2_score"].nunique() > 1
    assert results["r2_score"].is_monotonic_decreasing
    assert forecaster.estimator.alpha == results.loc[0, "alpha"]
    np.testing.assert_array_equal(forecaster.lags, results.loc[0, "lags"])
