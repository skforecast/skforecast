# Unit test _warn_n_jobs_study_optimize
# ==============================================================================
import re
import warnings
import pytest
from skforecast.exceptions import IgnoredArgumentWarning
from skforecast.model_selection._utils import _warn_n_jobs_study_optimize


@pytest.mark.parametrize("n_jobs", [2, -1], ids=lambda x: f"n_jobs: {x}")
def test_warn_n_jobs_study_optimize_IgnoredArgumentWarning_when_n_jobs_is_not_1(
    n_jobs
):
    """
    Test IgnoredArgumentWarning is raised when `kwargs_study_optimize` has an
    `n_jobs` other than 1, and the dict is not modified.
    """
    kwargs_study_optimize = {'n_jobs': n_jobs, 'timeout': 10}

    warn_msg = re.escape(
        f"`n_jobs` of `kwargs_study_optimize` is ignored ({n_jobs}): the trials "
        f"of a Bayesian search are evaluated one at a time, since they share "
        f"the forecaster."
    )
    with pytest.warns(IgnoredArgumentWarning, match=warn_msg):
        _warn_n_jobs_study_optimize(kwargs_study_optimize)

    assert kwargs_study_optimize == {'n_jobs': n_jobs, 'timeout': 10}


@pytest.mark.parametrize(
    "kwargs_study_optimize",
    [{}, {'n_jobs': 1}, {'timeout': 10}],
    ids=lambda x: f"kwargs_study_optimize: {x}"
)
def test_warn_n_jobs_study_optimize_no_warning_when_n_jobs_is_1_or_not_passed(
    kwargs_study_optimize
):
    """
    Test that no warning is raised when `kwargs_study_optimize` has no
    `n_jobs`, or it is 1, the value used.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _warn_n_jobs_study_optimize(kwargs_study_optimize)
