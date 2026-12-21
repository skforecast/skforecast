"""
Tests of static_widgets.py (static progress bars of the documentation
notebooks). Run them with
`python -m pytest tools/docs/execute_notebooks -q -p no:cacheprovider`.
"""

import json
import sys
from pathlib import Path

import pytest

TOOL_DIR = Path(__file__).parent

sys.path.insert(0, str(TOOL_DIR))
try:
    import static_widgets
finally:
    sys.path.remove(str(TOOL_DIR))

FULL_BAR = "█" * static_widgets.BAR_WIDTH


def tqdm_state(label, suffix, value, total, bar_style=""):
    """Saved widget state of a tqdm bar, with the texts as tqdm writes them."""
    return {
        "box": {
            "model_name": "HBoxModel",
            "state": {
                "children": ["IPY_MODEL_left", "IPY_MODEL_bar", "IPY_MODEL_right"]
            },
        },
        "left": {
            "model_name": "HTMLModel",
            "state": {"value": label.replace(" ", "\u2007")},
        },
        "bar": {
            "model_name": "FloatProgressModel",
            "state": {"value": value, "max": total, "bar_style": bar_style},
        },
        "right": {
            "model_name": "HTMLModel",
            "state": {"value": suffix.replace(" ", "\u2007").replace("<", "&lt;")},
        },
    }


def widget_output():
    return {
        "output_type": "display_data",
        "metadata": {},
        "data": {
            static_widgets.WIDGET_VIEW: {"model_id": "box"},
            "text/plain": ["HBox(children=(HTML(value=''), FloatProgress(value=0.0)))"],
        },
    }


def write_notebook(path, outputs, state=None):
    notebook = {
        "cells": [
            {
                "cell_type": "code",
                "execution_count": 1,
                "metadata": {},
                "outputs": outputs,
                "source": ["results = grid_search_forecaster(...)"],
            }
        ],
        "metadata": {},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    if state is not None:
        notebook["metadata"]["widgets"] = {
            static_widgets.WIDGET_STATE: {"state": state}
        }
    path.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n")


def outputs_of(path):
    return json.loads(path.read_text())["cells"][0]["outputs"]


@pytest.mark.parametrize(
    "label, suffix, total, expected",
    [
        # Bar of `leave=False` closed between two refreshes: the value is the
        # total, the text is one step behind.
        (
            "params grid:  75%",
            " 3/4 [00:00<00:00, 23.26it/s]",
            4,
            f"params grid: 100%|{FULL_BAR}| 4/4 [00:00<00:00, 23.26it/s]",
        ),
        # Loop that ends before the first refresh.
        (
            "params grid:   0%",
            " 0/3 [00:00<?, ?it/s]",
            3,
            f"params grid: 100%|{FULL_BAR}| 3/3 [00:00<?, ?it/s]",
        ),
        # Without description, the label is the percentage in three characters.
        (
            " 90%",
            " 9/10 [00:00<00:00, 16.79it/s]",
            10,
            f"100%|{FULL_BAR}| 10/10 [00:00<00:00, 16.79it/s]",
        ),
        # Text already up to date (`leave=True`): nothing changes.
        (
            "lags grid: 100%",
            " 2/2 [00:01<00:00,  1.59it/s]",
            2,
            f"lags grid: 100%|{FULL_BAR}| 2/2 [00:01<00:00,  1.59it/s]",
        ),
    ],
)
def test_progress_bar_writes_the_final_counters_when_the_value_is_the_total(
    label, suffix, total, expected
):
    bar = static_widgets._progress_bar("box", tqdm_state(label, suffix, total, total))

    assert bar is not None
    assert bar["text/plain"] == [expected]
    assert static_widgets.FULL_BAR_HTML in bar["text/html"][0]
    assert "100%</span>" in bar["text/html"][0]


def test_progress_bar_keeps_the_text_of_an_interrupted_bar():
    state = tqdm_state(
        "params grid:  75%", " 3/4 [00:00<00:00, 23.26it/s]", 3, 4, "danger"
    )

    bar = static_widgets._progress_bar("box", state)

    assert bar is not None
    assert bar["text/plain"][0].startswith("params grid:  75%|")
    assert " 3/4 [" in bar["text/plain"][0]
    assert static_widgets.BAR_COLORS["danger"] in bar["text/html"][0]


def test_convert_notebook_finishes_the_bar_of_a_widget(tmp_path):
    path = tmp_path / "guide.ipynb"
    state = tqdm_state("params grid:  75%", " 3/4 [00:00<00:00, 23.26it/s]", 4, 4)
    write_notebook(path, [widget_output()], state)

    assert static_widgets.convert_notebook(path) == (1, 0)

    data = outputs_of(path)[0]["data"]
    assert data["text/plain"] == [
        f"params grid: 100%|{FULL_BAR}| 4/4 [00:00<00:00, 23.26it/s]"
    ]
    assert not static_widgets.has_widgets(path)


def test_convert_notebook_corrects_bars_converted_with_a_text_behind(tmp_path):
    path = tmp_path / "guide.ipynb"
    behind = static_widgets._progress_bar_html(
        "params grid:  75%", 1.0, " 3/4 [00:00<00:00, 23.26it/s]",
        static_widgets.BAR_COLORS["success"],
    )
    running = static_widgets._progress_bar_html(
        " 96%", 0.96, " 24/25 [00:01<00:00, 20.00it/s]",
        static_widgets.BAR_COLORS["danger"],
    )
    done = static_widgets._progress_bar_html(
        "100%", 1.0, " 4/4 [00:00<00:00,  8.86it/s]",
        static_widgets.BAR_COLORS["success"],
    )
    texts = [
        (behind, f"params grid:  75%|{FULL_BAR}| 3/4 [00:00<00:00, 23.26it/s]"),
        # Interrupted at 96%: its text bar is also drawn full, but it is not
        # a finished bar.
        (running, f" 96%|{FULL_BAR}| 24/25 [00:01<00:00, 20.00it/s]"),
        (done, f"100%|{FULL_BAR}| 4/4 [00:00<00:00,  8.86it/s]"),
    ]
    write_notebook(
        path,
        [
            {
                "output_type": "display_data",
                "metadata": {},
                "data": {"text/html": [bar_html], "text/plain": [text]},
            }
            for bar_html, text in texts
        ],
    )

    assert static_widgets.convert_notebook(path) == (1, 0)

    outputs = outputs_of(path)
    assert outputs[0]["data"]["text/plain"] == [
        f"params grid: 100%|{FULL_BAR}| 4/4 [00:00<00:00, 23.26it/s]"
    ]
    assert "params grid: 100%</span>" in outputs[0]["data"]["text/html"][0]
    assert "4/4 [00:00&lt;00:00, 23.26it/s]" in outputs[0]["data"]["text/html"][0]
    assert outputs[1]["data"] == {"text/html": [running], "text/plain": [texts[1][1]]}
    assert outputs[2]["data"] == {"text/html": [done], "text/plain": [texts[2][1]]}

    # Running it again changes nothing.
    content = path.read_text()
    assert static_widgets.convert_notebook(path) == (0, 0)
    assert path.read_text() == content
