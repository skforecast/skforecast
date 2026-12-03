# Unit test _escape_html
# ==============================================================================
import pytest
from skforecast.utils import _escape_html


@pytest.mark.parametrize(
    "value, expected",
    [
        ("plain text", "plain text"),
        ("<b>a & b</b>", "&lt;b&gt;a &amp; b&lt;/b&gt;"),
        ("\"a\" 'b'", "&quot;a&quot; &#x27;b&#x27;"),
        (None, "None"),
        (3, "3"),
        ([1, "<a>"], "[1, &#x27;&lt;a&gt;&#x27;]"),
        ({"k": 1.5}, "{&#x27;k&#x27;: 1.5}"),
    ],
    ids=lambda value: f"value: {value}",
)
def test_escape_html_output(value, expected):
    """
    Test that _escape_html converts any value to text and replaces the
    characters `&`, `<`, `>`, `"` and `'` with their HTML entities.
    """
    results = _escape_html(value)

    assert results == expected
