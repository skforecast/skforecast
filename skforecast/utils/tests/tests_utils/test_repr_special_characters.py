# Unit test __repr__ and _repr_html_ with special characters in the values shown
# ==============================================================================
import ast
from html.parser import HTMLParser
from pathlib import Path
import pytest
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import FunctionTransformer, StandardScaler
import skforecast
from skforecast.direct import ForecasterDirect, ForecasterDirectMultiVariate
from skforecast.drift_detection import PopulationDriftDetector, RangeDriftDetector
from skforecast.experimental._splitter import TimeSeriesSplitter
from skforecast.model_selection import OneStepAheadFold, TimeSeriesFold
from skforecast.preprocessing import (
    ConformalIntervalCalibrator,
    RollingFeatures,
    RollingFeaturesClassification,
)
from skforecast.recursive import (
    ForecasterEquivalentDate,
    ForecasterRecursive,
    ForecasterRecursiveClassifier,
    ForecasterRecursiveMultiSeries,
    ForecasterStats,
)
from skforecast.stats import Arima

# Fixtures
index = pd.date_range("2020-01-01", periods=40, freq="D")
values = np.sin(np.arange(40)) + 2.0
values_2 = np.cos(np.arange(40)) + 2.0

# Name with characters that have a meaning in HTML, and the text expected in
# the HTML representation.
name_html = "<b>a & b</b>"
name_html_escaped = "&lt;b&gt;a &amp; b&lt;/b&gt;"
# Name with a control character, and the text expected when it is printed.
name_control = "name\x1b[2J"
name_control_escaped = "name\\x1b[2J"

# Tags used by the templates of the HTML representations.
template_tags = {
    "style", "div", "p", "details", "summary", "ul", "li", "strong", "a",
    "span", "em", "h2",
}
metadata_attributes = [
    "forecaster_id", "skforecast_version", "python_version", "creation_date",
    "fit_date",
]

# Methods that build the HTML representations with f-strings.
template_methods = {"_repr_html_", "_build_estimators_repr_html"}
# Expressions interpolated in those methods that do not go through
# `_escape_html`: they are not values of the object, or they are fragments
# built from values that are already escaped.
template_expressions_not_escaped = {
    # Identifier of the style block, name of the class and version in a link.
    "unique_id", "type(self).__name__", "__version__", "skforecast.__version__",
    # Colors of the style block.
    "background_color", "section_color",
    # Fragments returned by `_preprocess_repr(as_html=True)`.
    "params", "training_range_", "series_names_in_", "exog_names_in_",
    "transformer_series",
    # Fragments built in the method from escaped values.
    "params_html", "estimators_html", "series_value_html", "exog_names_html",
    "context_range_html", "groups_html", "index_freq_info", "weights_html",
    # Parts of a text that is escaped after joining them.
    "series_name", "index_range.astype(str).to_list()",
}


class TagCollector(HTMLParser):
    """
    Collect the names of the tags of an HTML text.
    """

    def __init__(self):
        super().__init__()
        self.tags = set()

    def handle_starttag(self, tag, attrs):
        self.tags.add(tag)


def get_html_tags(html_repr):
    """
    Return the set of tags found in an HTML text.
    """
    collector = TagCollector()
    collector.feed(html_repr)
    collector.close()

    return collector.tags


class InterpolationCollector(ast.NodeVisitor):
    """
    Collect the expressions interpolated in the f-strings of a piece of code
    that are not a call to `_escape_html`.
    """

    def __init__(self):
        self.interpolations = []

    @staticmethod
    def is_escape_html_call(node):
        return (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "_escape_html"
        )

    def visit_Call(self, node):
        # A text built inside `_escape_html(...)` is escaped as a whole.
        if not self.is_escape_html_call(node):
            self.generic_visit(node)

    def visit_FormattedValue(self, node):
        if not self.is_escape_html_call(node.value):
            self.interpolations.append((node.lineno, ast.unparse(node.value)))
            self.generic_visit(node)


def get_template_interpolations_not_escaped(package_dir):
    """
    Read the source code of the package and return the names of the methods
    that build an HTML representation, and the interpolations of their
    f-strings that neither go through `_escape_html` nor are in
    `template_expressions_not_escaped`, as `file:line: expression`.
    """
    methods = []
    not_escaped = []
    for path in sorted(Path(package_dir).rglob("*.py")):
        file = path.relative_to(package_dir)
        if "tests" in file.parts:
            continue
        for node in ast.walk(ast.parse(path.read_bytes())):
            if not isinstance(node, ast.FunctionDef):
                continue
            if node.name not in template_methods:
                continue
            methods.append(f"{file.as_posix()}:{node.lineno}: {node.name}")
            collector = InterpolationCollector()
            collector.visit(node)
            not_escaped.extend(
                f"{file.as_posix()}:{lineno}: {expression}"
                for lineno, expression in collector.interpolations
                if expression not in template_expressions_not_escaped
            )

    return methods, not_escaped


def make_forecaster_recursive(name):
    """
    ForecasterRecursive fitted with `name` as series, exog and window
    feature name, and a transformer whose representation has angle brackets.
    """
    forecaster = ForecasterRecursive(
        estimator       = LinearRegression(),
        lags            = 3,
        window_features = RollingFeatures(
            stats=["mean"], window_sizes=3, features_names=[name]
        ),
        transformer_y   = FunctionTransformer(func=np.log1p, inverse_func=np.expm1),
    )
    forecaster.fit(
        y    = pd.Series(values, index=index, name=name),
        exog = pd.DataFrame({f"{name}_exog": values_2}, index=index),
    )

    return forecaster


def make_forecaster_direct(name):
    """
    ForecasterDirect fitted with `name` as series, exog and window feature name.
    """
    forecaster = ForecasterDirect(
        estimator       = LinearRegression(),
        lags            = 3,
        steps           = 2,
        window_features = RollingFeatures(
            stats=["mean"], window_sizes=3, features_names=[name]
        ),
    )
    forecaster.fit(
        y    = pd.Series(values, index=index, name=name),
        exog = pd.DataFrame({f"{name}_exog": values_2}, index=index),
    )

    return forecaster


def make_forecaster_recursive_multiseries(name):
    """
    ForecasterRecursiveMultiSeries fitted with `name` as series and exog name,
    and as key of `series_weights` and `transformer_series`.
    """
    forecaster = ForecasterRecursiveMultiSeries(
        estimator          = LinearRegression(),
        lags               = 3,
        series_weights     = {name: 2.0, "series_2": 1.0},
        transformer_series = {
            name: StandardScaler(),
            "series_2": StandardScaler(),
            "_unknown_level": StandardScaler(),
        },
    )
    forecaster.fit(
        series = {
            name: pd.Series(values, index=index),
            "series_2": pd.Series(values_2, index=index),
        },
        exog   = pd.DataFrame({f"{name}_exog": values_2}, index=index),
    )

    return forecaster


def make_forecaster_direct_multivariate(name):
    """
    ForecasterDirectMultiVariate fitted with `name` as level, series and exog
    name.
    """
    forecaster = ForecasterDirectMultiVariate(
        estimator = LinearRegression(),
        level     = name,
        lags      = 3,
        steps     = 2,
    )
    forecaster.fit(
        series = pd.DataFrame({name: values, "series_2": values_2}, index=index),
        exog   = pd.DataFrame({f"{name}_exog": values_2}, index=index),
    )

    return forecaster


def make_forecaster_recursive_classifier(name):
    """
    ForecasterRecursiveClassifier fitted with `name` as series and exog name,
    and as one of the classes.
    """
    forecaster = ForecasterRecursiveClassifier(
        estimator = LogisticRegression(),
        lags      = 3,
    )
    forecaster.fit(
        y    = pd.Series(np.where(values > 2, name, "b"), index=index, name=name),
        exog = pd.DataFrame({f"{name}_exog": values_2}, index=index),
    )

    return forecaster


def make_forecaster_stats(name):
    """
    ForecasterStats fitted with `name` as series and exog name.
    """
    forecaster = ForecasterStats(estimator=Arima(order=(1, 0, 0)))
    forecaster.fit(
        y    = pd.Series(values, index=index, name=name),
        exog = pd.DataFrame({f"{name}_exog": values_2}, index=index),
    )

    return forecaster


def make_forecaster_equivalent_date(name):
    """
    ForecasterEquivalentDate fitted with `name` as series name and forecaster
    id.
    """
    forecaster = ForecasterEquivalentDate(offset=7, n_offsets=1, forecaster_id=name)
    forecaster.fit(y=pd.Series(values, index=index, name=name))

    return forecaster


def make_range_drift_detector(name):
    """
    RangeDriftDetector fitted with `name` as series and exog name, and as one
    of the values of a categorical exog.
    """
    detector = RangeDriftDetector()
    detector.fit(
        series = pd.DataFrame({name: values}, index=index),
        exog   = pd.DataFrame(
            {
                f"{name}_exog": values_2,
                "exog_category": pd.Categorical([name, "b"] * 20),
            },
            index=index,
        ),
    )

    return detector


def make_population_drift_detector(name):
    """
    PopulationDriftDetector fitted with `name` as feature name.
    """
    detector = PopulationDriftDetector(chunk_size=4)
    detector.fit(pd.DataFrame({name: values}, index=index))

    return detector


def make_rolling_features(name):
    """
    RollingFeatures with `name` as feature name.
    """
    return RollingFeatures(stats=["mean"], window_sizes=3, features_names=[name])


def make_rolling_features_classification(name):
    """
    RollingFeaturesClassification with `name` as feature name.
    """
    return RollingFeaturesClassification(
        stats=["mode"], window_sizes=3, features_names=[name]
    )


def make_conformal_interval_calibrator(name):
    """
    ConformalIntervalCalibrator fitted with `name` as series name.
    """
    calibrator = ConformalIntervalCalibrator(nominal_coverage=0.8)
    calibrator.fit(
        y_true          = pd.Series(values, index=index, name=name),
        y_pred_interval = pd.DataFrame(
            {"lower_bound": values - 0.5, "upper_bound": values + 0.5},
            index=index,
        ),
    )

    return calibrator


def make_time_series_fold(name):
    """
    TimeSeriesFold with `name` as `initial_train_size`.
    """
    return TimeSeriesFold(steps=3, initial_train_size=name)


def make_one_step_ahead_fold(name):
    """
    OneStepAheadFold with `name` as `initial_train_size`.
    """
    return OneStepAheadFold(initial_train_size=name)


def make_time_series_splitter(name):
    """
    TimeSeriesSplitter of a dict with `name` as series name. The series names
    are not shown in its representation, `name` is set as the version.
    """
    splitter = TimeSeriesSplitter(
        {
            name: pd.Series(values, index=index),
            "series_2": pd.Series(values_2, index=index),
        }
    )
    splitter.skforecast_version = name

    return splitter


make_objects = [
    make_forecaster_recursive,
    make_forecaster_direct,
    make_forecaster_recursive_multiseries,
    make_forecaster_direct_multivariate,
    make_forecaster_recursive_classifier,
    make_forecaster_stats,
    make_forecaster_equivalent_date,
    make_range_drift_detector,
    make_population_drift_detector,
    make_rolling_features,
    make_rolling_features_classification,
    make_conformal_interval_calibrator,
    make_time_series_fold,
    make_one_step_ahead_fold,
    make_time_series_splitter,
]


@pytest.mark.parametrize(
    "make_object",
    make_objects,
    ids=lambda make_object: make_object.__name__.removeprefix("make_"),
)
def test_repr_html_shows_values_with_html_characters_as_text(make_object):
    """
    Test that `_repr_html_` shows as text the values that contain characters
    with a meaning in HTML (names of series, exog, features and classes,
    categorical values and the attributes with information of the object):
    each value is escaped once and the only tags are those of the template.
    """
    obj = make_object(name_html)
    html_repr = obj._repr_html_()
    n_shown = html_repr.count(name_html_escaped)

    assert name_html not in html_repr
    assert n_shown >= 1
    assert "&amp;lt;" not in html_repr
    assert "&amp;amp;" not in html_repr
    assert get_html_tags(html_repr) <= template_tags

    # Attributes with information of the object, whatever their value.
    attributes = [
        attribute for attribute in metadata_attributes
        if hasattr(obj, attribute) and getattr(obj, attribute) != name_html
    ]
    for attribute in attributes:
        setattr(obj, attribute, name_html)
    html_repr = obj._repr_html_()

    assert name_html not in html_repr
    assert html_repr.count(name_html_escaped) == n_shown + len(attributes)
    assert "&amp;lt;" not in html_repr
    assert "&amp;amp;" not in html_repr
    assert get_html_tags(html_repr) <= template_tags


@pytest.mark.parametrize(
    "make_object",
    [
        make_object for make_object in make_objects
        if make_object is not make_time_series_splitter
    ],
    ids=lambda make_object: make_object.__name__.removeprefix("make_"),
)
def test_repr_shows_control_characters_escaped(make_object):
    """
    Test that `__repr__` shows the control characters of the values in their
    escaped form, so that they are not sent to the console when the object is
    printed.
    """
    obj = make_object(name_control)
    text_repr = repr(obj)

    assert "\x1b" not in text_repr
    assert name_control_escaped in text_repr


def test_repr_html_templates_escape_every_interpolated_value():
    """
    Test that every value interpolated in the templates of the HTML
    representations goes through `_escape_html`. It reads the source code, so
    it also covers the values that the other tests do not fill with special
    characters. A new interpolation has to be wrapped with `_escape_html` or,
    if it is already HTML, added to `template_expressions_not_escaped`.
    """
    package_dir = Path(skforecast.__file__).parent
    methods, not_escaped = get_template_interpolations_not_escaped(package_dir)

    assert len(methods) > 0
    assert not_escaped == []
