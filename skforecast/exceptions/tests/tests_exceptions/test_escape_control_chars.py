# Unit test _escape_control_chars
# ==============================================================================
import pytest
from skforecast.exceptions.exceptions import _escape_control_chars


@pytest.mark.parametrize(
    "text, expected",
    [
        ("text\twith tab\nand line break", "text\twith tab\nand line break"),
        ("accents and symbols: ñ é → 日本", "accents and symbols: ñ é → 日本"),
        ("a\x1b[2Jb", "a\\x1b[2Jb"),
        ("a\rb\x00c\x7fd\x9be", "a\\rb\\x00c\\x7fd\\x9be"),
        (None, "None"),
        (3, "3"),
    ],
    ids=lambda text: f"text: {text!r}",
)
def test_escape_control_chars_output(text, expected):
    """
    Test that _escape_control_chars replaces the control characters with
    their escaped form, keeps line breaks, tabs and any other character, and
    converts to text the values that are not a string.
    """
    results = _escape_control_chars(text)

    assert results == expected
