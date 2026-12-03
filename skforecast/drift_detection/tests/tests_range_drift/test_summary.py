# Unit test _summary
# ============================================================================== 
import pytest
from skforecast.drift_detection import RangeDriftDetector


def test_summary_no_out_of_range(capsys):
    """
    Test _summary when no out-of-range values are found.
    """
    out_of_range_series = []
    out_of_range_series_ranges = []
    out_of_range_exog = []
    out_of_range_exog_ranges = []

    RangeDriftDetector._summary(
        out_of_range_series=out_of_range_series,
        out_of_range_series_ranges=out_of_range_series_ranges,
        out_of_range_exog=out_of_range_exog,
        out_of_range_exog_ranges=out_of_range_exog_ranges
    )

    captured = capsys.readouterr()
    assert "No series with out-of-range values found." in captured.out
    assert "No exogenous variables with out-of-range values found." in captured.out


def test_summary_out_of_range_series(capsys):
    """
    Test _summary with out-of-range series.
    """
    out_of_range_series = ["series1", "series2"]
    out_of_range_series_ranges = [(1.0, 10.0), (2.0, 20.0)]
    out_of_range_exog = []
    out_of_range_exog_ranges = []

    RangeDriftDetector._summary(
        out_of_range_series=out_of_range_series,
        out_of_range_series_ranges=out_of_range_series_ranges,
        out_of_range_exog=out_of_range_exog,
        out_of_range_exog_ranges=out_of_range_exog_ranges
    )

    captured = capsys.readouterr()
    assert "'series1' has values outside the observed range [1.00000, 10.00000]." in captured.out
    assert "'series2' has values outside the observed range [2.00000, 20.00000]." in captured.out
    assert "No exogenous variables with out-of-range values found." in captured.out


def test_summary_out_of_range_exog(capsys):
    """
    Test _summary with out-of-range exogenous variables.
    """
    out_of_range_series = []
    out_of_range_series_ranges = []
    out_of_range_exog = {'series_1': ["exog1", "exog2"]}
    out_of_range_exog_ranges = {'series_1': [(0.0, 5.0), (10.0, 15.0)]}

    RangeDriftDetector._summary(
        out_of_range_series=out_of_range_series,
        out_of_range_series_ranges=out_of_range_series_ranges,
        out_of_range_exog=out_of_range_exog,
        out_of_range_exog_ranges=out_of_range_exog_ranges
    )

    captured = capsys.readouterr()
    assert "No series with out-of-range values found." in captured.out
    assert "'series_1': 'exog1' has values outside" in captured.out
    assert "'series_1': 'exog2' has values outside" in captured.out


def test_summary_both_out_of_range(capsys):
    """
    Test _summary with both out-of-range series and exogenous variables.
    """
    out_of_range_series = ["series1"]
    out_of_range_series_ranges = [(1.0, 10.0)]
    out_of_range_exog = ["exog1"]
    out_of_range_exog_ranges = [(0.0, 5.0)]

    RangeDriftDetector._summary(
        out_of_range_series=out_of_range_series,
        out_of_range_series_ranges=out_of_range_series_ranges,
        out_of_range_exog=out_of_range_exog,
        out_of_range_exog_ranges=out_of_range_exog_ranges
    )

    captured = capsys.readouterr()
    assert "'series1' has values outside the observed range [1.00000, 10.00000]." in captured.out
    assert "'exog1' has values outside the observed range [0.00000, 5.00000]." in captured.out


@pytest.mark.parametrize(
    "columns",
    ["200", "60"],
    ids=lambda x: f"columns: {x}"
)
def test_summary_panel_width(capsys, monkeypatch, columns):
    """
    Test _summary prints a panel as wide as the panels of the skforecast
    warnings (88 characters) in a wide console, also when its content is
    short, and no wider than the console when it is narrower (rich uses one
    column less in legacy Windows consoles).
    """
    monkeypatch.setenv("COLUMNS", columns)
    RangeDriftDetector._summary(
        out_of_range_series=[],
        out_of_range_series_ranges=[],
        out_of_range_exog=[],
        out_of_range_exog_ranges=[]
    )

    captured = capsys.readouterr()
    widths = {len(line) for line in captured.out.splitlines()}
    assert len(widths) == 1
    if columns == "200":
        assert widths == {88}
    else:
        assert widths.pop() in (59, 60)


def test_summary_shows_names_and_values_with_special_characters_as_text(
    capsys, monkeypatch
):
    """
    Test _summary shows as text the names and values that contain square
    brackets (console markup), colons (emoji codes) or control characters.
    """
    # Console wide enough for the panel, so that the messages are not wrapped.
    monkeypatch.setenv("COLUMNS", "120")
    RangeDriftDetector._summary(
        out_of_range_series=["sales [bold]", "ratio:a:b"],
        out_of_range_series_ranges=[(1.0, 10.0), (2.0, 20.0)],
        out_of_range_exog=["price [/kg]", "exog\x1b[2J"],
        out_of_range_exog_ranges=[(0.0, 5.0), {"[red]"}]
    )

    captured = capsys.readouterr()
    assert "\x1b[2J" not in captured.out
    assert (
        "'sales [bold]' has values outside the observed range [1.00000, 10.00000]."
        in captured.out
    )
    assert (
        "'ratio:a:b' has values outside the observed range [2.00000, 20.00000]."
        in captured.out
    )
    assert (
        "'price [/kg]' has values outside the observed range [0.00000, 5.00000]."
        in captured.out
    )
    assert (
        "'exog\\x1b[2J' has values not seen during training. Seen values: {'[red]'}."
        in captured.out
    )
