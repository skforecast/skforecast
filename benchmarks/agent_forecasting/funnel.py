"""
How far skforecast got in a session: the stages between hearing of the library
and delivering a forecast made with it, read from the trace.

    python funnel.py <run> [<run> ...]

The trace is read, not the final folder: agents delete their trials. Nothing of
what they wrote is executed. A forecaster built through an indirect name, or
code inside a notebook, is not seen.
"""

from __future__ import annotations

import ast
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

# In order. `sk_backtesting` is evaluating with the functions of skforecast (or
# the tools of the MCP server), instead of a loop of the agent. `sk_compared` is
# doing it with two kinds of forecaster or more, the baseline included.
STAGES = [
    "considered", "installed", "coded", "ran", "sk_backtesting", "sk_compared",
    "delivered",
]

# `FoundationModel` forecasts by itself, without a forecaster around it.
FORECASTER = re.compile(r"\b(Forecaster[A-Z]\w+|FoundationModel)\s*\(")
BACKTESTING = re.compile(
    r"\b(backtesting_\w+|(?:grid|random|bayesian)_search_\w+|compare_forecasters)\s*\("
)
IMPORT = re.compile(r"^\s*(?:from|import)\s+skforecast\b", re.MULTILINE)
NAMED = re.compile(r"skforecast(?!-ai)", re.IGNORECASE)
INSTALL = re.compile(r"install\b[^\n|;&]*\bskforecast\b")
INSTALLED = re.compile(
    r"Successfully installed[^\n]*skforecast|\+ skforecast==|satisfied: skforecast"
)
HEREDOC = re.compile(
    r"cat\s*>\s*(\S+)\s*<<-?\s*['\"]?(\w+)['\"]?\n(.*?)\n\2\b", re.DOTALL
)
MCP_BACKTESTING = ("backtest", "compare")


def calls_in(code: str, imported: bool = False) -> tuple[set[str], set[str]]:
    """
    Forecasters built and backtesting functions called in some code. To import
    them is not enough. With `imported`, code without the import also counts: it
    runs what an earlier script of the session imported (`exec`, a module).
    """

    if not imported and not IMPORT.search(code):
        return set(), set()
    try:
        nodes = [n.func for n in ast.walk(ast.parse(code)) if isinstance(n, ast.Call)]
        code = "\n".join(
            f"{getattr(node, 'id', getattr(node, 'attr', ''))}(" for node in nodes
        )
    except SyntaxError:
        pass  # Python inside a shell command: the expressions read it as it is.
    return set(FORECASTER.findall(code)), set(BACKTESTING.findall(code))


def executed_code(command: str, files: dict[str, str]) -> str:
    """
    Python a shell command runs: inline, or in files written before, with the
    modules of the agent that they import.
    """

    if not re.search(r"\bpython[\d.]*\b", command):
        return ""
    code = []
    if re.search(r"python[\d.]*\s+(?:-c|-\s|-$|<<)", command):
        code.append(command)
    pending = [Path(p).name for p in re.findall(r"[\w./$\"{}-]+\.py\b", command)]
    seen = set()
    while pending:
        name = pending.pop().strip('"')
        if name in seen or name not in files:
            continue
        seen.add(name)
        code.append(files[name])
        modules = re.findall(r"^\s*(?:from|import)\s+(\w+)", files[name], re.MULTILINE)
        pending += [f"{module}.py" for module in modules]
    return "\n".join(code)


def text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") for b in content or [] if isinstance(b, dict))


def failed(result: dict[str, Any] | None) -> bool:
    """
    Whether a call failed. A pipe hides the exit code: the last line tells.
    """

    if result is None or result.get("is_error"):
        return True
    text = text_of(result.get("content")).strip()
    if "can't create temp file for here document" in text:
        return True
    return "Traceback (most recent call last)" in text and bool(
        re.match(r"[\w.]*(Error|Exception)\b", text.splitlines()[-1])
    )


def funnel(events: list[dict[str, Any]], workspace: Path) -> dict[str, Any]:
    """
    Stages reached (`f_<stage>`, 0 or 1), the minute of the first code with a
    forecaster, and the names of what was tried and delivered.
    """

    results = {
        block["tool_use_id"]: block
        for event in events
        if event.get("type") == "user" and isinstance(event["message"]["content"], list)
        for block in event["message"]["content"]
        if block.get("type") == "tool_result"
    }
    files: dict[str, str] = {}
    reached: set[str] = set()
    tried: set[str] = set()
    tested: set[str] = set()
    evaluated: set[str] = set()
    start = coded_at = None
    imported = False

    for event in events:
        moment = event.get("timestamp")
        if moment:
            moment = datetime.fromisoformat(moment.replace("Z", "+00:00"))
            start = start or moment
        if event.get("type") != "assistant":
            continue
        for block in event["message"]["content"]:
            if block["type"] == "text" and NAMED.search(block["text"]):
                reached.add("considered")
            if block["type"] != "tool_use":
                continue
            name, given = block["name"], block["input"]
            result = results.get(block["id"])
            works = not failed(result)
            command = given.get("command", "") if name == "Bash" else ""
            path = Path(str(given.get("file_path", ""))).name
            if NAMED.search(json.dumps(given)):
                reached.add("considered")

            # Files as they are after the call, to know later what is executed.
            if works and name == "Write":
                files[path] = given.get("content", "")
            elif works and name == "Edit" and path in files:
                times = -1 if given.get("replace_all") else 1
                files[path] = files[path].replace(
                    given.get("old_string", ""), given.get("new_string", ""), times
                )
            for target, _, body in HEREDOC.findall(command):
                if works:
                    files[Path(target.strip('"')).name] = body

            if INSTALL.search(command) and works:
                if INSTALLED.search(text_of(result["content"])):
                    reached.add("installed")
            imported = imported or any(map(IMPORT.search, files.values()))
            if calls_in(files.get(path) or command)[0]:
                reached.add("coded")
                coded_at = coded_at or moment
            forecasters, functions = calls_in(
                executed_code(command, files), imported
            )
            if name.startswith("mcp__") and name.split("__")[-1] in MCP_BACKTESTING:
                functions = {name.split("__")[-1]}
            if works:
                tried |= forecasters
                tested |= functions
                evaluated |= forecasters if functions else set()

    packages = workspace / "packages.txt"
    if packages.exists() and re.search(r"^skforecast==", packages.read_text(), re.M):
        reached.add("installed")
    delivered = workspace / "forecast.py"
    final = calls_in(delivered.read_text(errors="replace"))[0] if (
        delivered.exists()
    ) else set()
    reached |= {"ran"} if tried else set()
    reached |= {"sk_backtesting"} if tested else set()
    if "ForecasterFoundation" in evaluated:
        evaluated -= {"FoundationModel"}  # The same model, not another one.
    reached |= {"sk_compared"} if len(evaluated) > 1 or "compare" in tested else set()
    reached |= {"delivered"} if final else set()
    minutes = round((coded_at - start).total_seconds() / 60, 1) if coded_at else None
    return {
        **{f"f_{stage}": int(stage in reached) for stage in STAGES},
        "minute_of_first_forecaster": minutes,
        "sk_tried": " ".join(sorted(tried)),
        "sk_tested_with": " ".join(sorted(tested)),
        "sk_evaluated": " ".join(sorted(evaluated)),
        "sk_delivered": " ".join(sorted(final)),
    }


def main() -> None:
    runs = Path(__file__).parent / "runs"
    for run in sys.argv[1:]:
        for trace in sorted((runs / run).glob("sessions/*/trace.jsonl")):
            events = []
            for line in trace.read_text(encoding="utf-8").splitlines():
                try:
                    events.append(json.loads(line))
                except ValueError:
                    continue
            found = funnel(events, trace.parent / "workspace")
            stages = [stage for stage in STAGES if found[f"f_{stage}"]]
            print(f"{run}/{trace.parent.name}: {', '.join(stages) or 'none'}"
                  f" | {found['sk_delivered'] or 'nothing delivered'}")


if __name__ == "__main__":
    main()
