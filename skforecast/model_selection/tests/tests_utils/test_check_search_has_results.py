# Unit test _check_search_has_results
# ==============================================================================
import re
import warnings
import pytest
import numpy as np
import pandas as pd
from skforecast.model_selection._utils import (
    _check_search_has_results,
    _SearchWarnings
)


@pytest.mark.parametrize("candidate_name", ["candidate", "trial"])
@pytest.mark.parametrize(
    "metric_values, n_candidates, n_skipped, expected",
    [([np.nan, pd.NA], 2, 0,
      "The metric 'm' is NaN in the 2 {name}s evaluated, so the best one cannot "
      "be selected. Check the warnings of the search, or use another metric (the "
      "first one ranks the {name}s)."),
     ([np.nan], 1, 0,
      "The metric 'm' is NaN in the only {name} evaluated, so the best one "
      "cannot be selected. Check the warnings of the search, or use another "
      "metric (the first one ranks the {name}s)."),
     ([np.nan, np.nan], 5, 3,
      "The metric 'm' is NaN in the 2 {name}s evaluated (of 5), so the best one "
      "cannot be selected. Check the warnings of the search, or use another "
      "metric (the first one ranks the {name}s)."),
     ([], 3, 3,
      "None of the 3 {name}s could be evaluated, so the search has no results. "
      "First error:\nKeyError: 'error 0'"),
     ([], 1, 1,
      "The only {name} could not be evaluated, so the search has no results. "
      "First error:\nKeyError: 'error 0'"),
     ([], 0, 0, "No {name} was completed, so the search has no results.")],
    ids=["all_nan", "one_nan", "nan_and_errors", "all_errors", "one_error", "none"]
)
def test_check_search_has_results_ValueError_when_no_valid_metric(
    metric_values, n_candidates, n_skipped, expected, candidate_name
):
    """
    Test that a ValueError is raised when no candidate has a valid value of
    the metric, after the warning of the candidates skipped. Its cause is the
    first error only when no candidate could be evaluated.
    """
    search_warnings = _SearchWarnings(
        n_candidates=n_candidates, candidate_name=candidate_name
    )
    errors = [KeyError(f"error {i}") for i in range(n_skipped)]
    for i, error in enumerate(errors):
        search_warnings.add_skipped(lags=None, params={"p": i}, error=error)

    err_msg = re.escape(expected.format(name=candidate_name))
    with (
        warnings.catch_warnings(record=True) as record,
        pytest.raises(ValueError, match=f"^{err_msg}$") as exc_info
    ):
        warnings.simplefilter("always")
        _check_search_has_results(
            metric_values   = metric_values,
            metric_name     = "m",
            search_warnings = search_warnings
        )

    assert exc_info.value.__cause__ is (
        errors[0] if errors and not metric_values else None
    )
    assert len(record) == (1 if n_skipped else 0)
    if n_skipped:
        assert str(record[0].message).startswith(
            f"Parameters skipped: {n_skipped} of {n_candidates} {candidate_name}s"
        )


@pytest.mark.parametrize(
    "metric_values", [[1.0], [np.nan, 0.5], [np.inf, np.nan], [pd.NA, 0.5]], ids=str
)
def test_check_search_has_results_does_nothing_when_a_metric_is_valid(metric_values):
    """
    Test that nothing is raised or shown when at least one candidate has a
    value of the metric that is not NaN.
    """
    search_warnings = _SearchWarnings(n_candidates=3)
    search_warnings.add_skipped(lags=None, params={}, error=ValueError("error"))

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _check_search_has_results(
            metric_values   = metric_values,
            metric_name     = "m",
            search_warnings = search_warnings
        )
