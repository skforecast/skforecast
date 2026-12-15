# Unit test __repr__, _repr_html_ FoundationModel
# ==============================================================================
from skforecast.foundation._foundation_model import FoundationModel

# Fixtures
from .fixtures_adapters import y
from .fixtures_chronos import FakePipeline


def _make_model(**kwargs):
    """
    Create a FoundationModel with a fake Chronos pipeline injected.
    """
    m = FoundationModel("autogluon/chronos-2-small", model=FakePipeline(), **kwargs)
    return m


# ==============================================================================
# Tests __repr__
# ==============================================================================
def test_repr_output():
    """
    Test that __repr__ contains all expected fields, including model
    parameters.
    """
    model = _make_model(context_length=512)
    result = repr(model)

    for field in [
        "FoundationModel", "Model ID:", "Context length: 512",
        "Model parameters:", "Last fit date: None",
        "Skforecast version:", "Python version:",
    ]:
        assert field in result


def test_repr_shows_model_parameters():
    """
    Test that __repr__ includes adapter parameters (excluding model_id).
    """
    model = _make_model(context_length=256)
    result = repr(model)
    assert "context_length" in result
    assert "256" in result


# ==============================================================================
# Tests _repr_html_
# ==============================================================================
def test_repr_html_before_fit():
    """
    Test that _repr_html_ before fit returns valid HTML with structure,
    class name, General Information, Model Parameters, API Reference,
    User Guide, and 'Not fitted' indicator.
    """
    model = _make_model(context_length=512)
    result = model._repr_html_()

    for fragment in [
        "<div", "</div>", "<details", "<summary>",
        "FoundationModel", "General Information",
        "Model Parameters", "context_length", "512",
        "API Reference", "User Guide",
    ]:
        assert fragment in result


def test_repr_html_after_fit():
    """
    After fit, _repr_html_ no longer shows 'Not fitted'.
    """
    model = _make_model()
    model.fit(series=y)
    result = model._repr_html_()
    assert "Not fitted" not in result


# ==============================================================================
# Tests special characters in the values shown
# ==============================================================================
def test_repr_and_repr_html_with_special_characters_in_values():
    """
    Test that _repr_html_ shows as text a model id with characters that have
    a meaning in HTML, and that __repr__ shows the control characters escaped.
    """
    model = _make_model()
    model.adapter.model_id = "<b>a & b</b>"
    result = model._repr_html_()

    assert "<b>a & b</b>" not in result
    assert "<strong>Model ID:</strong> &lt;b&gt;a &amp; b&lt;/b&gt;</li>" in result
    assert "&amp;lt;" not in result
    assert "&amp;amp;" not in result

    model.adapter.model_id = "name\x1b[2J"
    result = repr(model)

    assert "\x1b" not in result
    assert "Model ID: name\\x1b[2J" in result


# ==============================================================================
# Tests past_only_exog in the representations
# ==============================================================================
def test_repr_and_repr_html_show_past_only_exog():
    """
    Test that __repr__ and _repr_html_ show `past_only_exog` with the model
    parameters, also when nothing is declared.
    """
    model = _make_model(past_only_exog=["comp", "price"])

    assert "'past_only_exog': ['comp', 'price']" in repr(model)
    html = model._repr_html_()
    assert "<strong>past_only_exog:</strong>" in html
    assert "comp" in html and "price" in html
    assert "'past_only_exog': None" in repr(_make_model())


def test_repr_and_repr_html_show_the_location_of_the_weights():
    """
    Test that __repr__ and _repr_html_ show the location of the weights
    passed in `model`, and that the line is not shown without it or with a
    backend object.
    """
    model = FoundationModel("autogluon/chronos-2-small", model="my-user/my-chronos")
    assert "Model weights: my-user/my-chronos \n" in repr(model)
    assert (
        "<li><strong>Model weights:</strong> my-user/my-chronos</li>"
        in model._repr_html_()
    )

    for model in [FoundationModel("autogluon/chronos-2-small"), _make_model()]:
        assert "Model weights" not in repr(model)
        assert "Model weights" not in model._repr_html_()
