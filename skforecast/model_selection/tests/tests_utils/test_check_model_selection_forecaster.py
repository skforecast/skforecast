# Unit test check_model_selection_forecaster
# ==============================================================================
import re
import inspect
import pytest
import skforecast.model_selection as model_selection
from skforecast.model_selection._utils import (
    MODEL_SELECTION_FUNCTIONS,
    check_model_selection_forecaster
)

# NOTE: Forecasters accepted by each public function of `model_selection`,
# written out as in their docstrings, not read from
# `MODEL_SELECTION_FUNCTIONS`, so the tests check the table.
ACCEPTED_FORECASTERS = {
    "backtesting_forecaster": [
        "ForecasterRecursive", "ForecasterDirect",
        "ForecasterRecursiveClassifier", "ForecasterEquivalentDate"
    ],
    "backtesting_forecaster_multiseries": [
        "ForecasterRecursiveMultiSeries", "ForecasterDirectMultiVariate",
        "ForecasterRnn"
    ],
    "backtesting_stats": ["ForecasterStats"],
    "backtesting_foundation": ["ForecasterFoundation"],
    "grid_search_forecaster": [
        "ForecasterRecursive", "ForecasterDirect", "ForecasterRecursiveClassifier"
    ],
    "random_search_forecaster": [
        "ForecasterRecursive", "ForecasterDirect", "ForecasterRecursiveClassifier"
    ],
    "bayesian_search_forecaster": [
        "ForecasterRecursive", "ForecasterDirect", "ForecasterRecursiveClassifier"
    ],
    "grid_search_forecaster_multiseries": [
        "ForecasterRecursiveMultiSeries", "ForecasterDirectMultiVariate",
        "ForecasterRnn"
    ],
    "random_search_forecaster_multiseries": [
        "ForecasterRecursiveMultiSeries", "ForecasterDirectMultiVariate",
        "ForecasterRnn"
    ],
    "bayesian_search_forecaster_multiseries": [
        "ForecasterRecursiveMultiSeries", "ForecasterDirectMultiVariate",
        "ForecasterRnn"
    ],
    "grid_search_stats": ["ForecasterStats"],
    "random_search_stats": ["ForecasterStats"],
    "grid_search_equivalent_date": ["ForecasterEquivalentDate"],
    "bayesian_search_foundation": ["ForecasterFoundation"],
}
FORECASTER_NAMES = sorted(
    {name for names in ACCEPTED_FORECASTERS.values() for name in names}
)


def make_forecaster(forecaster_name):
    """
    Instance of an empty class with the name of a forecaster: the check only
    reads the name of the class, so no estimator, keras or foundation model is
    needed.
    """
    return type(forecaster_name, (), {})()


def test_check_model_selection_forecaster_functions_are_the_public_functions():
    """
    Test that `MODEL_SELECTION_FUNCTIONS` covers every forecaster and that its
    functions are the public functions of `model_selection`, so a new function
    or forecaster that is not added to the table makes the test fail.
    """
    functions = {
        function
        for tasks in MODEL_SELECTION_FUNCTIONS.values()
        for function in tasks.values()
        if function is not None
    }
    public_functions = {
        name for name in model_selection.__all__
        if name not in ["TimeSeriesFold", "OneStepAheadFold"]
    }

    assert functions == public_functions == set(ACCEPTED_FORECASTERS)
    assert sorted(MODEL_SELECTION_FUNCTIONS) == FORECASTER_NAMES


@pytest.mark.parametrize(
    "function_name",
    list(ACCEPTED_FORECASTERS),
    ids=lambda name: f"function: {name}"
)
def test_check_model_selection_forecaster_docstring_lists_accepted_forecasters(function_name):
    """
    Test that the type of the `forecaster` parameter in the docstring of each
    public function lists the forecasters it accepts.
    """
    docstring = inspect.getdoc(getattr(model_selection, function_name))
    forecaster_types = re.search(r"^forecaster : (.+)$", docstring, re.MULTILINE)

    assert set(forecaster_types.group(1).split(", ")) == set(
        ACCEPTED_FORECASTERS[function_name]
    )


@pytest.mark.parametrize(
    "function_name, forecaster_name",
    [
        (function_name, forecaster_name)
        for function_name, names in ACCEPTED_FORECASTERS.items()
        for forecaster_name in names
    ],
    ids=lambda name: name
)
def test_check_model_selection_forecaster_no_error_when_forecaster_accepted(
    function_name, forecaster_name
):
    """
    Test that no error is raised when the function accepts the forecaster.
    """
    check_model_selection_forecaster(
        forecaster    = make_forecaster(forecaster_name),
        function_name = function_name
    )


@pytest.mark.parametrize(
    "function_name, forecaster_name",
    [
        (function_name, forecaster_name)
        for function_name, names in ACCEPTED_FORECASTERS.items()
        for forecaster_name in FORECASTER_NAMES
        if forecaster_name not in names
    ],
    ids=lambda name: name
)
def test_check_model_selection_forecaster_TypeError_when_forecaster_not_accepted(
    function_name, forecaster_name
):
    """
    Test that TypeError is raised for every forecaster that the function does
    not accept.
    """
    err_msg = re.escape(
        f"`{function_name}` does not accept a `{forecaster_name}`"
    )
    with pytest.raises(TypeError, match=err_msg):
        check_model_selection_forecaster(
            forecaster    = make_forecaster(forecaster_name),
            function_name = function_name
        )


@pytest.mark.parametrize(
    "function_name, forecaster_name, err_msg",
    [
        ("backtesting_forecaster", "ForecasterRecursiveMultiSeries",
         "`backtesting_forecaster` does not accept a "
         "`ForecasterRecursiveMultiSeries`. Use "
         "`backtesting_forecaster_multiseries` instead."),
        ("backtesting_forecaster", "ForecasterRnn",
         "`backtesting_forecaster` does not accept a `ForecasterRnn`. Use "
         "`backtesting_forecaster_multiseries` instead."),
        ("backtesting_stats", "ForecasterFoundation",
         "`backtesting_stats` does not accept a `ForecasterFoundation`. Use "
         "`backtesting_foundation` instead."),
        ("grid_search_forecaster", "ForecasterStats",
         "`grid_search_forecaster` does not accept a `ForecasterStats`. Use "
         "`grid_search_stats` instead."),
        ("grid_search_forecaster", "ForecasterEquivalentDate",
         "`grid_search_forecaster` does not accept a "
         "`ForecasterEquivalentDate`. Use `grid_search_equivalent_date` "
         "instead."),
        ("grid_search_forecaster_multiseries", "ForecasterRecursiveClassifier",
         "`grid_search_forecaster_multiseries` does not accept a "
         "`ForecasterRecursiveClassifier`. Use `grid_search_forecaster` "
         "instead."),
        ("bayesian_search_forecaster", "ForecasterEquivalentDate",
         "`bayesian_search_forecaster` does not accept a "
         "`ForecasterEquivalentDate`, and `ForecasterEquivalentDate` has no "
         "bayesian search. Use `grid_search_equivalent_date` instead."),
        ("bayesian_search_forecaster", "ForecasterStats",
         "`bayesian_search_forecaster` does not accept a `ForecasterStats`, "
         "and `ForecasterStats` has no bayesian search. Use "
         "`grid_search_stats` or `random_search_stats` instead."),
        ("random_search_stats", "ForecasterFoundation",
         "`random_search_stats` does not accept a `ForecasterFoundation`, "
         "and `ForecasterFoundation` has no random search. Use "
         "`bayesian_search_foundation` instead."),
    ],
    ids=lambda value: value if not value.startswith("`") else ""
)
def test_check_model_selection_forecaster_TypeError_message_names_function(
    function_name, forecaster_name, err_msg
):
    """
    Test that the error names the function to use with the forecaster: the
    one of the same task, or the searches of the forecaster when it does not
    have that kind of search.
    """
    with pytest.raises(TypeError, match=re.escape(err_msg) + "$"):
        check_model_selection_forecaster(
            forecaster    = make_forecaster(forecaster_name),
            function_name = function_name
        )


def test_check_model_selection_forecaster_TypeError_when_forecaster_unknown():
    """
    Test that the error lists the accepted forecasters when the forecaster is
    not a skforecast forecaster (custom class or subclass with another name).
    """
    err_msg = re.escape(
        "`backtesting_forecaster` does not accept a `MyForecaster`. Accepted "
        "forecasters: ['ForecasterRecursive', 'ForecasterDirect', "
        "'ForecasterRecursiveClassifier', 'ForecasterEquivalentDate']."
    )
    with pytest.raises(TypeError, match=err_msg):
        check_model_selection_forecaster(
            forecaster    = make_forecaster("MyForecaster"),
            function_name = "backtesting_forecaster"
        )
