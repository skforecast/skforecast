"""
Checks of `funnel` with invented traces: `python -m pytest test_funnel.py`.
"""

from pathlib import Path

from funnel import funnel

CODE = (
    "from skforecast.recursive import ForecasterRecursive\n"
    "from skforecast.model_selection import backtesting_forecaster\n"
    "forecaster = ForecasterRecursive(lags=3)\n"
    "backtesting_forecaster(forecaster)\n"
)
ERROR = "Traceback (most recent call last)\nValueError: x"


def stages(*calls, workspace=Path("/nonexistent")):
    events = []
    for number, (name, given, result) in enumerate(calls):
        stamp = {"timestamp": f"2026-01-01T00:0{number}:00Z"}
        use = {"type": "tool_use", "id": str(number), "name": name, "input": given}
        answer = {
            "type": "tool_result", "tool_use_id": str(number), "content": result
        }
        events += [
            {"type": "assistant", "message": {"content": [use]}, **stamp},
            {"type": "user", "message": {"content": [answer]}, **stamp},
        ]
    found = funnel(events, workspace)
    return {key[2:] for key, value in found.items() if key[:2] == "f_" and value}


def write(name, code):
    return "Write", {"file_path": f"/w/{name}", "content": code}, "ok"


def bash(command, result="mae 3"):
    return "Bash", {"command": command}, result


def test_script_that_backtests():
    assert stages(write("a.py", CODE), bash(".venv/bin/python a.py")) == {
        "considered", "coded", "ran", "sk_backtesting"
    }


def test_two_kinds_of_forecaster_are_a_comparison():
    baseline = CODE.replace("ForecasterRecursive", "ForecasterEquivalentDate")
    reached = stages(
        write("a.py", CODE), bash("python a.py"),
        write("b.py", baseline), bash("python b.py"),
    )
    assert "sk_compared" in reached
    chronos = CODE.replace(
        "ForecasterRecursive(lags=3)", "ForecasterFoundation(FoundationModel('m'))"
    )
    assert "sk_compared" not in stages(write("c.py", chronos), bash("python c.py"))


def test_script_that_fails_does_not_count_as_run():
    assert stages(write("a.py", CODE), bash("python a.py", ERROR)) == {
        "considered", "coded"
    }


def test_module_of_the_agent_imported_by_the_script():
    reached = stages(
        write("lib.py", CODE), write("b.py", "import lib"), bash("python b.py | tail")
    )
    assert "ran" in reached


def test_import_alone_does_not_count():
    code = "from skforecast.recursive import ForecasterRecursive\n"
    assert stages(write("a.py", code), bash("python a.py")) == {"considered"}


def test_heredoc():
    command = f"cat > $TMPDIR/a.py <<'EOT'\n{CODE}EOT\npython $TMPDIR/a.py"
    assert {"ran", "sk_backtesting"} <= stages(bash(command))


def test_tools_of_the_mcp_server():
    assert stages(("mcp__skforecast-ai__backtest", {"plan_id": "p"}, "{}")) == {
        "sk_backtesting"
    }


def test_installation():
    ok = "Successfully installed numpy-2 skforecast-0.28.0"
    assert "installed" in stages(bash("pip install skforecast", ok))
    assert "installed" not in stages(bash("pip install skforecast", "SSLError"))


def test_naming_skforecast_ai_is_not_considering_skforecast():
    assert stages(bash("ls skforecast-ai")) == set()


def test_delivered(tmp_path):
    (tmp_path / "forecast.py").write_text(CODE)
    assert "delivered" in stages(bash("ls"), workspace=tmp_path)


def test_foundation_model_without_a_forecaster():
    code = (
        "from skforecast.foundation import FoundationModel\n"
        "FoundationModel('amazon/chronos-3-small').fit(y).predict(steps=3)\n"
    )
    assert stages(write("a.py", code), bash("python a.py")) == {
        "considered", "coded", "ran"
    }


def test_script_that_runs_the_imports_of_another():
    later = "exec(open('a.py').read())\nbacktesting_forecaster(forecaster)\n"
    script = write("a.py", CODE.replace("backtesting_forecaster(f", "# (f"))
    assert "sk_backtesting" in stages(script, write("b.py", later), bash("python b.py"))
    assert stages(write("b.py", later), bash("python b.py")) == set()
