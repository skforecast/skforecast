# Unit tests for bayesian_search_foundation
# ==============================================================================
import os
import re
import pickle
import warnings
import pytest
import numpy as np
import pandas as pd
from copy import deepcopy
from functools import partialmethod
from unittest.mock import patch

import optuna
from tqdm import tqdm

from skforecast.exceptions import IgnoredArgumentWarning, SaveLoadSkforecastWarning
from skforecast.foundation import ForecasterFoundation, FoundationModel
from skforecast.foundation._adapters import ChronosAdapter
from skforecast.model_selection import (
    backtesting_foundation,
    bayesian_search_foundation,
)
from skforecast.model_selection._split import TimeSeriesFold, OneStepAheadFold
from skforecast.recursive import ForecasterRecursive
from sklearn.linear_model import Ridge

# Fixtures from the foundation test suite
from skforecast.foundation.tests.tests_forecaster_foundation.fixtures_forecaster_foundation import (
    FakePipeline,
    make_forecaster,
    record_pipeline_inputs,
    y,
    series_wide,
    exog,
    df_exog,
)
from skforecast.foundation.tests.tests_foundation_models.fixtures_nori import (
    FakeNoriRegressor,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)
tqdm.__init__ = partialmethod(tqdm.__init__, disable=True)

PATCH_DEEPCOPY = "skforecast.model_selection._search.deepcopy_forecaster"


# ==============================================================================
# TypeError: wrong forecaster type
# ==============================================================================

def test_TypeError_bayesian_search_foundation_wrong_forecaster_type():
    """
    TypeError is raised when forecaster is not a ForecasterFoundation instance.
    """
    forecaster = ForecasterRecursive(estimator=Ridge(), lags=2)
    cv = TimeSeriesFold(steps=5, initial_train_size=40)

    def search_space(trial):
        return {"context_length": trial.suggest_categorical("context_length", [24, 48])}

    err_msg = re.escape(
        "`bayesian_search_foundation` does not accept a "
        "`ForecasterRecursive`. Use `bayesian_search_forecaster` instead."
    )
    with pytest.raises(TypeError, match=err_msg):
        bayesian_search_foundation(
            forecaster=forecaster,
            series=y,
            cv=cv,
            search_space=search_space,
            metric="mean_absolute_error",
            n_trials=2,
            return_best=False,
        )


# ==============================================================================
# TypeError: wrong cv type
# ==============================================================================

def test_TypeError_bayesian_search_foundation_cv_is_OneStepAheadFold():
    """
    TypeError is raised when cv is OneStepAheadFold (not supported for foundation).
    """
    forecaster = make_forecaster()
    cv = OneStepAheadFold(initial_train_size=40)

    def search_space(trial):
        return {"context_length": trial.suggest_categorical("context_length", [24, 48])}

    with patch(PATCH_DEEPCOPY, side_effect=deepcopy):
        err_msg = re.escape(
            "`cv` must be a `TimeSeriesFold` instance. Got OneStepAheadFold. "
            "`OneStepAheadFold` is not supported for `ForecasterFoundation`."
        )
        with pytest.raises(TypeError, match=err_msg):
            bayesian_search_foundation(
                forecaster=forecaster,
                series=y,
                cv=cv,
                search_space=search_space,
                metric="mean_absolute_error",
                n_trials=2,
                return_best=False,
            )


# ==============================================================================
# ValueError: search_space key mismatch
# ==============================================================================

def test_ValueError_bayesian_search_foundation_search_space_key_mismatch():
    """
    ValueError is raised when search_space dict keys do not match trial.params keys.
    """
    forecaster = make_forecaster()
    cv = TimeSeriesFold(steps=5, initial_train_size=40)

    def search_space(trial):
        # Dict key 'context_length' but suggest name is 'ctx_len' -> mismatch
        return {"context_length": trial.suggest_categorical("ctx_len", [24, 48])}

    with patch(PATCH_DEEPCOPY, side_effect=deepcopy):
        err_msg = re.escape(
            "`search_space` dict keys must match the names passed to "
            "`trial.suggest_*()`."
        )
        with pytest.raises(ValueError, match=err_msg):
            bayesian_search_foundation(
                forecaster=forecaster,
                series=y,
                cv=cv,
                search_space=search_space,
                metric="mean_absolute_error",
                n_trials=2,
                return_best=False,
            )


# ==============================================================================
# Single-series: basic shape / column / sort check
# ==============================================================================

def test_bayesian_search_foundation_single_series():
    """
    Single pd.Series: results DataFrame has correct shape, columns, and is
    sorted ascending by the metric. study is an optuna Study.
    """
    forecaster = make_forecaster()
    cv = TimeSeriesFold(steps=5, initial_train_size=40)
    n_trials = 2

    def search_space(trial):
        return {
            "context_length": trial.suggest_categorical("context_length", [24, 48])
        }

    with patch(PATCH_DEEPCOPY, side_effect=deepcopy):
        results, study = bayesian_search_foundation(
            forecaster=forecaster,
            series=y,
            cv=cv,
            search_space=search_space,
            metric="mean_absolute_error",
            n_trials=n_trials,
            return_best=False,
            show_progress=False,
        )

    assert isinstance(results, pd.DataFrame)
    assert len(results) == n_trials

    assert results.columns.tolist() == [
        "trial_number", "levels", "params", "mean_absolute_error", "n_evaluated",
        "context_length"
    ]
    # 2 folds of 5 steps
    assert results["n_evaluated"].tolist() == [10, 10]

    # Sorted ascending for regression
    metric_vals = results["mean_absolute_error"].tolist()
    assert metric_vals == sorted(metric_vals)

    assert isinstance(study, optuna.Study)

    # levels column contains the resolved level name
    assert all(lv == ["y"] for lv in results["levels"])


def test_bayesian_search_foundation_uses_the_model_passed_by_the_user(monkeypatch):
    """
    Test that every trial of the search, run on copies of the forecaster
    made by `deepcopy_forecaster` (not patched here), predicts with the
    model passed by the user in `model`, without loading the weights of
    `model_id`, and that the best parameters keep it.
    """

    def load_pipeline(self):
        if self._model is None:
            raise AssertionError("The weights of `model_id` were loaded.")

    class CountingPipeline(FakePipeline):
        calls = 0

        def predict_quantiles(self, *args, **kwargs):
            self.calls += 1
            return super().predict_quantiles(*args, **kwargs)

    monkeypatch.setattr(ChronosAdapter, "_load_pipeline", load_pipeline)
    pipeline = CountingPipeline()
    forecaster = ForecasterFoundation(
        estimator=FoundationModel("autogluon/chronos-2-small", model=pipeline)
    )
    cv = TimeSeriesFold(steps=5, initial_train_size=40)

    def search_space(trial):
        return {
            "context_length": trial.suggest_categorical("context_length", [24, 48])
        }

    results, _ = bayesian_search_foundation(
        forecaster=forecaster,
        series=y,
        cv=cv,
        search_space=search_space,
        metric="mean_absolute_error",
        n_trials=2,
        return_best=True,
        show_progress=False,
    )

    # 2 trials of 2 folds
    assert pipeline.calls == 4
    assert results["n_evaluated"].tolist() == [10, 10]
    assert forecaster.estimator.adapter._model is pipeline


# ==============================================================================
# Multi-series: aggregated metric column names
# ==============================================================================

def test_bayesian_search_foundation_multi_series_aggregated_columns():
    """
    Multi-series (series_wide): when add_aggregated_metric is True the results
    DataFrame contains aggregated metric columns (e.g. metric__weighted_average).
    """
    forecaster = make_forecaster()
    cv = TimeSeriesFold(steps=5, initial_train_size=40)
    n_trials = 2

    def search_space(trial):
        return {
            "context_length": trial.suggest_categorical("context_length", [24, 48])
        }

    with patch(PATCH_DEEPCOPY, side_effect=deepcopy):
        results, study = bayesian_search_foundation(
            forecaster=forecaster,
            series=series_wide,
            cv=cv,
            search_space=search_space,
            metric="mean_absolute_error",
            n_trials=n_trials,
            return_best=False,
            show_progress=False,
        )

    assert isinstance(results, pd.DataFrame)
    assert len(results) == n_trials

    # Aggregated metric columns must be present
    agg_cols = {
        "mean_absolute_error__weighted_average",
        "mean_absolute_error__average",
        "mean_absolute_error__pooling",
    }
    assert agg_cols.issubset(set(results.columns))

    # No bare 'mean_absolute_error' column (it was expanded to aggregated names)
    assert "mean_absolute_error" not in results.columns

    assert "lags" not in results.columns

    # 2 folds of 5 steps, summed over the 2 series
    assert results["n_evaluated"].tolist() == [20, 20]

    assert isinstance(study, optuna.Study)


# ==============================================================================
# return_best: original forecaster is refitted with the best params
# ==============================================================================

def test_bayesian_search_foundation_return_best():
    """
    When return_best=True the original forecaster is refitted with the best
    parameters found during the search.
    """
    forecaster = make_forecaster()
    cv = TimeSeriesFold(steps=5, initial_train_size=40)
    n_trials = 2

    def search_space(trial):
        return {
            "context_length": trial.suggest_categorical("context_length", [24, 48])
        }

    with patch(PATCH_DEEPCOPY, side_effect=deepcopy):
        results, _ = bayesian_search_foundation(
            forecaster=forecaster,
            series=y,
            cv=cv,
            search_space=search_space,
            metric="mean_absolute_error",
            n_trials=n_trials,
            return_best=True,
            show_progress=False,
        )

    best_context_length = results.loc[0, "context_length"]
    assert forecaster.context_length == best_context_length
    assert forecaster.is_fitted


# ==============================================================================
# Callable metric: column name matches function __name__
# ==============================================================================

def test_bayesian_search_foundation_callable_metric():
    """
    When a callable is passed as metric the results column name is the
    function's __name__ attribute.
    """
    forecaster = make_forecaster()
    cv = TimeSeriesFold(steps=5, initial_train_size=40)
    n_trials = 2

    def my_mae(y_true, y_pred):
        return np.mean(np.abs(y_true - y_pred))

    def search_space(trial):
        return {
            "context_length": trial.suggest_categorical("context_length", [24, 48])
        }

    with patch(PATCH_DEEPCOPY, side_effect=deepcopy):
        results, study = bayesian_search_foundation(
            forecaster=forecaster,
            series=y,
            cv=cv,
            search_space=search_space,
            metric=my_mae,
            n_trials=n_trials,
            return_best=False,
            show_progress=False,
        )

    assert isinstance(results, pd.DataFrame)
    assert len(results) == n_trials
    assert "my_mae" in results.columns
    assert "lags" not in results.columns


# ==============================================================================
# Exog passthrough: search completes without error when exog is provided
# ==============================================================================

def test_bayesian_search_foundation_with_exog():
    """
    When exog is provided the search completes and returns valid results.
    """
    forecaster = make_forecaster()
    cv = TimeSeriesFold(steps=5, initial_train_size=40)
    n_trials = 2

    def search_space(trial):
        return {
            "context_length": trial.suggest_categorical("context_length", [24, 48])
        }

    with patch(PATCH_DEEPCOPY, side_effect=deepcopy):
        results, study = bayesian_search_foundation(
            forecaster=forecaster,
            series=y,
            cv=cv,
            search_space=search_space,
            metric="mean_absolute_error",
            exog=exog,
            n_trials=n_trials,
            return_best=False,
            show_progress=False,
        )

    assert isinstance(results, pd.DataFrame)
    assert len(results) == n_trials
    assert "mean_absolute_error" in results.columns


# ==============================================================================
# List of metrics: all metric columns present in results
# ==============================================================================

def test_bayesian_search_foundation_list_of_metrics():
    """
    When metric is a list all metric names appear as columns in results and
    the DataFrame is sorted by the first metric.
    """
    forecaster = make_forecaster()
    cv = TimeSeriesFold(steps=5, initial_train_size=40)
    n_trials = 2

    def search_space(trial):
        return {
            "context_length": trial.suggest_categorical("context_length", [24, 48])
        }

    with patch(PATCH_DEEPCOPY, side_effect=deepcopy):
        results, _ = bayesian_search_foundation(
            forecaster=forecaster,
            series=y,
            cv=cv,
            search_space=search_space,
            metric=["mean_absolute_error", "mean_squared_error"],
            n_trials=n_trials,
            return_best=False,
            show_progress=False,
        )

    assert isinstance(results, pd.DataFrame)
    assert len(results) == n_trials
    assert "mean_absolute_error" in results.columns
    assert "mean_squared_error" in results.columns
    assert "lags" not in results.columns

    mae_vals = results["mean_absolute_error"].tolist()
    assert mae_vals == sorted(mae_vals)


# ==============================================================================
# Custom aggregate_metric: only requested aggregations appear
# ==============================================================================

def test_bayesian_search_foundation_custom_aggregate_metric():
    """
    When aggregate_metric is a custom subset only those aggregations appear
    as columns; the others are absent.
    """
    forecaster = make_forecaster()
    cv = TimeSeriesFold(steps=5, initial_train_size=40)
    n_trials = 2

    def search_space(trial):
        return {
            "context_length": trial.suggest_categorical("context_length", [24, 48])
        }

    with patch(PATCH_DEEPCOPY, side_effect=deepcopy):
        results, _ = bayesian_search_foundation(
            forecaster=forecaster,
            series=series_wide,
            cv=cv,
            search_space=search_space,
            metric="mean_absolute_error",
            aggregate_metric=["average"],
            n_trials=n_trials,
            return_best=False,
            show_progress=False,
        )

    assert isinstance(results, pd.DataFrame)
    assert "mean_absolute_error__average" in results.columns
    assert "mean_absolute_error__weighted_average" not in results.columns
    assert "mean_absolute_error__pooling" not in results.columns
    assert "lags" not in results.columns


# ==============================================================================
# ValueError: invalid aggregate_metric value
# ==============================================================================

def test_ValueError_bayesian_search_foundation_invalid_aggregate_metric():
    """
    ValueError is raised when aggregate_metric contains an unsupported value.
    """
    forecaster = make_forecaster()
    cv = TimeSeriesFold(steps=5, initial_train_size=40)

    def search_space(trial):
        return {"context_length": trial.suggest_categorical("context_length", [24, 48])}

    allowed = ["average", "weighted_average", "pooling"]
    err_msg = re.escape(
        f"Allowed `aggregate_metric` are: {allowed}. Got: ['invalid_method']."
    )
    with pytest.raises(ValueError, match=err_msg):
        bayesian_search_foundation(
            forecaster=forecaster,
            series=y,
            cv=cv,
            search_space=search_space,
            metric="mean_absolute_error",
            aggregate_metric=["invalid_method"],
            n_trials=2,
            return_best=False,
        )


# ==============================================================================
# ValueError: duplicate metric names
# ==============================================================================

def test_ValueError_bayesian_search_foundation_duplicate_metric_names():
    """
    ValueError is raised when two metrics in the list resolve to the same name.
    """
    forecaster = make_forecaster()
    cv = TimeSeriesFold(steps=5, initial_train_size=40)

    def search_space(trial):
        return {"context_length": trial.suggest_categorical("context_length", [24, 48])}

    err_msg = re.escape(
        "When `metric` is a `list`, each metric name must be unique."
    )
    with pytest.raises(ValueError, match=err_msg):
        bayesian_search_foundation(
            forecaster=forecaster,
            series=y,
            cv=cv,
            search_space=search_space,
            metric=["mean_absolute_error", "mean_absolute_error"],
            n_trials=2,
            return_best=False,
        )


def test_ValueError_bayesian_search_foundation_when_metric_named_n_evaluated():
    """
    ValueError is raised, before the first trial, when a metric is named
    `n_evaluated`, the column of the backtesting metrics with the number of
    points evaluated.
    """
    forecaster = make_forecaster()
    cv = TimeSeriesFold(steps=5, initial_train_size=40)

    def search_space(trial):  # pragma: no cover
        return {"context_length": trial.suggest_categorical("context_length", [24, 48])}

    def n_evaluated(y_true, y_pred):  # pragma: no cover
        return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))

    err_msg = re.escape(
        "The backtesting metrics include the column 'n_evaluated' with the "
        "number of points evaluated. Rename the metric 'n_evaluated' passed in "
        "`metric`."
    )
    with pytest.raises(ValueError, match=err_msg):
        bayesian_search_foundation(
            forecaster=forecaster,
            series=y,
            cv=cv,
            search_space=search_space,
            metric=["mean_absolute_error", n_evaluated],
            n_trials=2,
            return_best=False,
        )


# ==============================================================================
# return_best with multi-series: forecaster refitted on multi-series data
# ==============================================================================

def test_bayesian_search_foundation_return_best_multi_series():
    """
    When return_best=True with multi-series input the original forecaster is
    refitted with the best parameters found during the search.
    """
    forecaster = make_forecaster()
    cv = TimeSeriesFold(steps=5, initial_train_size=40)
    n_trials = 2

    def search_space(trial):
        return {
            "context_length": trial.suggest_categorical("context_length", [24, 48])
        }

    with patch(PATCH_DEEPCOPY, side_effect=deepcopy):
        results, _ = bayesian_search_foundation(
            forecaster=forecaster,
            series=series_wide,
            cv=cv,
            search_space=search_space,
            metric="mean_absolute_error",
            n_trials=n_trials,
            return_best=True,
            show_progress=False,
        )

    best_context_length = results.loc[0, "context_length"]
    assert forecaster.context_length == best_context_length
    assert forecaster.is_fitted


# ==============================================================================
# suppress_warnings smoke test
# ==============================================================================

def test_bayesian_search_foundation_suppress_warnings():
    """
    suppress_warnings=True completes without error and returns valid results.
    """
    forecaster = make_forecaster()
    cv = TimeSeriesFold(steps=5, initial_train_size=40)
    n_trials = 2

    def search_space(trial):
        return {
            "context_length": trial.suggest_categorical("context_length", [24, 48])
        }

    with patch(PATCH_DEEPCOPY, side_effect=deepcopy):
        results, study = bayesian_search_foundation(
            forecaster=forecaster,
            series=y,
            cv=cv,
            search_space=search_space,
            metric="mean_absolute_error",
            n_trials=n_trials,
            return_best=False,
            show_progress=False,
            suppress_warnings=True,
        )

    assert isinstance(results, pd.DataFrame)
    assert len(results) == n_trials
    assert isinstance(study, optuna.Study)


# ==============================================================================
# output_file: results file is created on disk
# ==============================================================================

def test_bayesian_search_foundation_output_file():
    """
    When output_file is provided the file is created on disk.
    """
    forecaster = make_forecaster()
    cv = TimeSeriesFold(steps=5, initial_train_size=40)
    n_trials = 2

    def search_space(trial):
        return {
            "context_length": trial.suggest_categorical("context_length", [24, 48])
        }

    output_file = "test_bayesian_search_foundation_output_file.txt"
    with patch(PATCH_DEEPCOPY, side_effect=deepcopy):
        _ = bayesian_search_foundation(
            forecaster=forecaster,
            series=y,
            cv=cv,
            search_space=search_space,
            metric="mean_absolute_error",
            n_trials=n_trials,
            return_best=False,
            show_progress=False,
            output_file=output_file,
        )

    assert os.path.isfile(output_file)
    os.remove(output_file)


# ==============================================================================
# kwargs_create_study: custom sampler is accepted
# ==============================================================================

def test_bayesian_search_foundation_kwargs_create_study():
    """
    When kwargs_create_study is provided it is forwarded to optuna.create_study.
    """
    from optuna.samplers import TPESampler

    forecaster = make_forecaster()
    cv = TimeSeriesFold(steps=5, initial_train_size=40)
    n_trials = 2

    def search_space(trial):
        return {
            "context_length": trial.suggest_categorical("context_length", [24, 48])
        }

    kwargs_create_study = {"sampler": TPESampler(seed=123, n_startup_trials=1)}
    with patch(PATCH_DEEPCOPY, side_effect=deepcopy):
        results, study = bayesian_search_foundation(
            forecaster=forecaster,
            series=y,
            cv=cv,
            search_space=search_space,
            metric="mean_absolute_error",
            n_trials=n_trials,
            return_best=False,
            show_progress=False,
            kwargs_create_study=kwargs_create_study,
        )

    assert isinstance(results, pd.DataFrame)
    assert len(results) == n_trials
    assert isinstance(study, optuna.Study)


# ==============================================================================
# kwargs_study_optimize: gc_after_trial flag is accepted
# ==============================================================================

def test_bayesian_search_foundation_kwargs_study_optimize():
    """
    When kwargs_study_optimize is provided it is forwarded to study.optimize.
    """
    forecaster = make_forecaster()
    cv = TimeSeriesFold(steps=5, initial_train_size=40)
    n_trials = 2

    def search_space(trial):
        return {
            "context_length": trial.suggest_categorical("context_length", [24, 48])
        }

    kwargs_study_optimize = {"gc_after_trial": True}
    with patch(PATCH_DEEPCOPY, side_effect=deepcopy):
        results, study = bayesian_search_foundation(
            forecaster=forecaster,
            series=y,
            cv=cv,
            search_space=search_space,
            metric="mean_absolute_error",
            n_trials=n_trials,
            return_best=False,
            show_progress=False,
            kwargs_study_optimize=kwargs_study_optimize,
        )

    assert isinstance(results, pd.DataFrame)
    assert len(results) == n_trials
    assert isinstance(study, optuna.Study)


# ==============================================================================
# kwargs_study_optimize: n_jobs is ignored with a warning
# ==============================================================================

def test_bayesian_search_foundation_IgnoredArgumentWarning_when_n_jobs_in_kwargs_study_optimize():
    """
    The `n_jobs` of kwargs_study_optimize is ignored with an
    IgnoredArgumentWarning, and the results are those of the search without it.
    """
    def search(**kwargs):
        with patch(PATCH_DEEPCOPY, side_effect=deepcopy):
            results, _ = bayesian_search_foundation(
                forecaster=make_forecaster(),
                series=y,
                cv=TimeSeriesFold(steps=5, initial_train_size=40),
                search_space=lambda trial: {
                    "context_length": trial.suggest_categorical(
                        "context_length", [24, 48]
                    )
                },
                metric="mean_absolute_error",
                n_trials=4,
                return_best=False,
                show_progress=False,
                **kwargs,
            )
        return results

    warn_msg = re.escape(
        "`n_jobs` of `kwargs_study_optimize` is ignored (2): the trials of a "
        "Bayesian search are evaluated one at a time, since they share the "
        "forecaster."
    )
    with pytest.warns(IgnoredArgumentWarning, match=warn_msg):
        results = search(kwargs_study_optimize={"n_jobs": 2})

    pd.testing.assert_frame_equal(results, search())


# ==============================================================================
# levels filtering: only requested series appear in results
# ==============================================================================

def test_bayesian_search_foundation_levels_filtering():
    """
    When levels is provided only those series appear in the results levels column.
    """
    forecaster = make_forecaster()
    cv = TimeSeriesFold(steps=5, initial_train_size=40)
    n_trials = 2

    def search_space(trial):
        return {
            "context_length": trial.suggest_categorical("context_length", [24, 48])
        }

    with patch(PATCH_DEEPCOPY, side_effect=deepcopy):
        results, _ = bayesian_search_foundation(
            forecaster=forecaster,
            series=series_wide,
            cv=cv,
            search_space=search_space,
            metric="mean_absolute_error",
            levels=["series_1"],
            n_trials=n_trials,
            return_best=False,
            show_progress=False,
        )

    assert isinstance(results, pd.DataFrame)
    assert len(results) == n_trials
    assert all(lv == ["series_1"] for lv in results["levels"])


# ==============================================================================
# verbose=True with return_best: print is produced and forecaster is fitted
# ==============================================================================

def test_bayesian_search_foundation_verbose_return_best(capsys):
    """
    When verbose=True and return_best=True the best-found parameters are printed
    and the original forecaster is refitted.
    """
    forecaster = make_forecaster()
    cv = TimeSeriesFold(steps=5, initial_train_size=40)
    n_trials = 2

    def search_space(trial):
        return {
            "context_length": trial.suggest_categorical("context_length", [24, 48])
        }

    with patch(PATCH_DEEPCOPY, side_effect=deepcopy):
        results, _ = bayesian_search_foundation(
            forecaster=forecaster,
            series=y,
            cv=cv,
            search_space=search_space,
            metric="mean_absolute_error",
            n_trials=n_trials,
            return_best=True,
            show_progress=False,
            verbose=True,
        )

    captured = capsys.readouterr()
    assert "best-found parameters" in captured.out
    assert forecaster.is_fitted


def test_bayesian_search_foundation_maximizes_metric_when_greater_is_better():
    """
    Test that a metric with `greater_is_better = True` is maximized: the
    study direction is 'maximize', the results are sorted in descending
    order and `return_best` refits the forecaster with the best trial. The
    fake pipeline predicts the same values in every trial, so the metric
    returns the number of calls to give each trial a different value.
    """
    forecaster = make_forecaster()
    cv = TimeSeriesFold(steps=5, initial_train_size=40)
    calls = []

    def increasing_metric(y_true, y_pred):
        calls.append(1)
        return float(len(calls))

    increasing_metric.greater_is_better = True

    def search_space(trial):
        return {
            "context_length": trial.suggest_categorical("context_length", [24, 48])
        }

    with patch(PATCH_DEEPCOPY, side_effect=deepcopy):
        results, study = bayesian_search_foundation(
            forecaster=forecaster,
            series=y,
            cv=cv,
            search_space=search_space,
            metric=increasing_metric,
            n_trials=3,
            return_best=True,
            show_progress=False,
        )

    assert study.direction == optuna.study.StudyDirection.MAXIMIZE
    assert results["increasing_metric"].is_monotonic_decreasing
    assert results["increasing_metric"].nunique() == 3
    assert results.loc[0, "trial_number"] == study.best_trial.number
    assert forecaster.context_length == results.loc[0, "context_length"]


def test_bayesian_search_foundation_skips_trials_whose_evaluation_fails():
    """
    Test that the trials whose backtesting fails are marked as failed and
    reported in the warning of the candidates skipped, identified by their
    number, instead of stopping the search.
    """
    from skforecast.model_selection._search import backtesting_foundation

    def backtesting_fails_with_48(forecaster, **kwargs):
        if forecaster.estimator.adapter.get_params()["context_length"] == 48:
            raise ValueError("Backtesting failed.")
        return backtesting_foundation(forecaster=forecaster, **kwargs)

    def search_space(trial):
        return {
            "context_length": trial.suggest_categorical("context_length", [24, 48])
        }

    forecaster = make_forecaster()
    with (
        patch(PATCH_DEEPCOPY, side_effect=deepcopy),
        patch(
            "skforecast.model_selection._search.backtesting_foundation",
            side_effect=backtesting_fails_with_48
        ),
        pytest.warns(RuntimeWarning, match="Parameters skipped") as record,
    ):
        results, study = bayesian_search_foundation(
            forecaster=forecaster,
            series=y,
            cv=TimeSeriesFold(steps=5, initial_train_size=40),
            search_space=search_space,
            metric="mean_absolute_error",
            n_trials=4,
            return_best=False,
            show_progress=False,
        )

    failed = [t.number for t in study.trials if t.state == optuna.trial.TrialState.FAIL]
    assert failed == [
        t.number for t in study.trials if t.params["context_length"] == 48
    ]
    assert len(results) == 4 - len(failed)
    message = [str(w.message) for w in record if "Parameters skipped" in str(w.message)][0]
    assert "ValueError: Backtesting failed." in message
    for trial_number in failed:
        assert f"  - trial {trial_number}, params: {{'context_length': 48}}" in message


def test_bayesian_search_foundation_ValueError_when_metric_is_nan_in_all_trials():
    """
    Test that, when the metric is NaN in every trial, the trials are reported
    in the warning of the candidates skipped, a ValueError is raised and the
    forecaster is not modified.
    """
    def nan_metric(y_true, y_pred):
        return np.nan

    def search_space(trial):
        return {
            "context_length": trial.suggest_categorical("context_length", [24, 48])
        }

    forecaster = make_forecaster()
    context_length = forecaster.context_length
    warn_msg = re.escape(
        "Parameters skipped: 2 of 2 trials raise an error or have a NaN metric, "
        "so they are not in the results.\n\n"
        "ValueError: The metric 'nan_metric' is NaN.\n"
    )
    err_msg = re.escape("The metric 'nan_metric' is NaN in the 2 trials evaluated")
    with (
        patch(PATCH_DEEPCOPY, side_effect=deepcopy),
        pytest.warns(RuntimeWarning, match=warn_msg),
        pytest.raises(ValueError, match=f"^{err_msg}")
    ):
        bayesian_search_foundation(
            forecaster=forecaster,
            series=y,
            cv=TimeSeriesFold(steps=5, initial_train_size=40),
            search_space=search_space,
            metric=nan_metric,
            n_trials=2,
            return_best=True,
            show_progress=False,
        )

    assert not forecaster.is_fitted
    assert forecaster.context_length == context_length


# ==============================================================================
# Columns declared in past_only_exog
# ==============================================================================

def test_bayesian_search_foundation_past_only_exog_kept_in_every_trial(monkeypatch):
    """
    Test that the search evaluates every trial with the columns declared in
    `past_only_exog` as past covariates only, through the real
    `deepcopy_forecaster` (no patch) and the `set_params` of each trial, and
    that the forecaster keeps its declaration after being refitted with the
    best parameters.
    """
    calls = record_pipeline_inputs(monkeypatch)
    forecaster = ForecasterFoundation(
        estimator=FoundationModel(
            "autogluon/chronos-2-small", context_length=48, past_only_exog="feat_b"
        )
    )
    cv = TimeSeriesFold(steps=5, initial_train_size=40)
    n_trials = 2

    def search_space(trial):
        return {
            "context_length": trial.suggest_categorical("context_length", [24, 48])
        }

    results, _ = bayesian_search_foundation(
        forecaster=forecaster,
        series=y,
        cv=cv,
        search_space=search_space,
        metric="mean_absolute_error",
        exog=df_exog,
        n_trials=n_trials,
        return_best=True,
        show_progress=False,
        verbose=False,
    )

    assert len(results) == n_trials
    assert results["mean_absolute_error"].notna().all()
    assert len(calls) == n_trials * 2
    for inputs in calls:
        assert sorted(inputs[0]["past_covariates"]) == ["feat_a", "feat_b"]
        assert sorted(inputs[0]["future_covariates"]) == ["feat_a"]
    assert forecaster.past_only_exog == "feat_b"
    assert forecaster.is_fitted is True


def test_bayesian_search_foundation_ValueError_when_past_only_exog_not_in_exog():
    """
    Test that a name declared in `past_only_exog` that is not a column of
    the exog raises ValueError before the search starts, instead of skipping
    every trial.
    """
    forecaster = make_forecaster(past_only_exog=["feat_a", "typo"])
    cv = TimeSeriesFold(steps=5, initial_train_size=40)

    def search_space(trial):
        return {
            "context_length": trial.suggest_categorical("context_length", [24, 48])
        }

    err_msg = re.escape(
        "`past_only_exog` contains names that are not in the historical exog "
        "of any series: ['typo']. Available exog columns: ['feat_a']."
    )
    with pytest.raises(ValueError, match=err_msg):
        bayesian_search_foundation(
            forecaster=forecaster,
            series=y,
            cv=cv,
            search_space=search_space,
            metric="mean_absolute_error",
            exog=exog,
            n_trials=2,
            return_best=False,
            show_progress=False,
        )


def test_bayesian_search_foundation_ValueError_when_the_model_of_the_user_was_not_saved():
    """
    Test that a forecaster loaded without the model passed by the user in
    `model` raises ValueError before the search starts, instead of skipping
    every trial.
    """
    forecaster = make_forecaster()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=SaveLoadSkforecastWarning)
        forecaster = pickle.loads(pickle.dumps(forecaster))
    cv = TimeSeriesFold(steps=5, initial_train_size=40)

    def search_space(trial):
        return {
            "context_length": trial.suggest_categorical("context_length", [24, 48])
        }

    err_msg = re.escape(
        "was not saved, so this FoundationModel cannot predict. Pass it again "
        "with `set_model(model)`"
    )
    with pytest.raises(ValueError, match=err_msg):
        bayesian_search_foundation(
            forecaster=forecaster,
            series=y,
            cv=cv,
            search_space=search_space,
            metric="mean_absolute_error",
            n_trials=2,
            return_best=False,
            show_progress=False,
        )


def test_bayesian_search_foundation_ValueError_when_past_only_exog_in_search_space():
    """
    Test that `past_only_exog` cannot be searched: it is a parameter of
    `FoundationModel`, not of the adapter.
    """
    forecaster = make_forecaster()
    cv = TimeSeriesFold(steps=5, initial_train_size=40)

    def search_space(trial):
        return {
            "past_only_exog": trial.suggest_categorical(
                "past_only_exog", ["feat_a", None]
            )
        }

    err_msg = re.escape(
        "The following keys in `search_space` are not valid parameters for "
        "ChronosAdapter: ['past_only_exog']."
    )
    with pytest.raises(ValueError, match=err_msg):
        bayesian_search_foundation(
            forecaster=forecaster,
            series=y,
            cv=cv,
            search_space=search_space,
            metric="mean_absolute_error",
            exog=exog,
            n_trials=2,
            return_best=False,
            show_progress=False,
        )


# ==============================================================================
# Point forecast: same metric as backtesting with quantiles
# ==============================================================================

def test_bayesian_search_foundation_point_estimate_metric_equals_backtesting_with_quantiles():
    """
    Test that the metric of each trial that sets `point_estimate` (Nori, whose
    fake backend returns the mean or the median of the context, neither of
    them the 0.5 quantile) is the one of `backtesting_foundation` with the
    same `point_estimate` and `quantiles`, since both use the point forecast
    of `predict`. The series is `y ** 2`: `y` is a straight line, so the mean
    and the median of the context are equal and both values give the same
    metric, which would not detect that `point_estimate` is ignored.
    """
    series = y ** 2
    forecaster = ForecasterFoundation(
        estimator=FoundationModel("Synthefy/Nori", model=FakeNoriRegressor())
    )
    cv = TimeSeriesFold(steps=5, initial_train_size=40)

    def search_space(trial):
        return {
            "point_estimate": trial.suggest_categorical(
                "point_estimate", ["mean", "median"]
            )
        }

    with patch(PATCH_DEEPCOPY, side_effect=deepcopy):
        results, _ = bayesian_search_foundation(
            forecaster=forecaster,
            series=series,
            cv=cv,
            search_space=search_space,
            metric="mean_absolute_error",
            n_trials=4,
            return_best=False,
            show_progress=False,
        )

    metric_per_point_estimate = dict(
        zip(results["point_estimate"], results["mean_absolute_error"])
    )
    assert set(metric_per_point_estimate) == {"mean", "median"}
    assert metric_per_point_estimate["mean"] != pytest.approx(
        metric_per_point_estimate["median"]
    )

    for point_estimate, metric_value in zip(
        results["point_estimate"], results["mean_absolute_error"]
    ):
        forecaster_trial = deepcopy(forecaster)
        forecaster_trial.set_params({"point_estimate": point_estimate})
        metric_quantiles, _ = backtesting_foundation(
            forecaster=forecaster_trial,
            series=series,
            cv=cv,
            metric="mean_absolute_error",
            quantiles=[0.1, 0.9],
            show_progress=False,
        )
        assert metric_value == pytest.approx(
            metric_quantiles.loc[0, "mean_absolute_error"]
        )


def test_bayesian_search_foundation_loads_the_weights_from_the_location_in_model(
    monkeypatch
):
    """
    Test that every trial of the search, run on copies of the forecaster
    made by `deepcopy_forecaster` (not patched here), loads the weights from
    the location passed in `model`, not from `model_id`, and that the best
    parameters keep that location.
    """

    loaded_from = []

    def load_pipeline(self):
        if self._model is None:
            loaded_from.append(self._weights_source())
            self._model = FakePipeline()

    monkeypatch.setattr(ChronosAdapter, "_load_pipeline", load_pipeline)

    forecaster = ForecasterFoundation(
        estimator=FoundationModel(
            "autogluon/chronos-2-small", model="my-user/my-chronos"
        )
    )
    cv = TimeSeriesFold(steps=5, initial_train_size=40)

    def search_space(trial):
        return {
            "context_length": trial.suggest_categorical("context_length", [24, 48])
        }

    bayesian_search_foundation(
        forecaster=forecaster,
        series=y,
        cv=cv,
        search_space=search_space,
        metric="mean_absolute_error",
        n_trials=2,
        return_best=True,
        show_progress=False,
    )

    assert len(loaded_from) > 0
    assert set(loaded_from) == {"my-user/my-chronos"}
    assert forecaster.estimator.adapter._model_path == "my-user/my-chronos"
