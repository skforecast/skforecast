"""
Grade the finished sessions of a run.

    python grade.py <run>

Reads `runs/<run>/` and writes there:

- `sessions.csv`: one row per session with what can be measured without
  reading it (error of the forecast, packages, skills and tools used, how far
  skforecast got, tokens).
- `review.csv`: one row per session with the questions of the rubric, to be
  answered by reading its final message and its code. Rows already answered
  are kept, and only the answers of `RUBRIC` count.
- `report.md`: the comparison of the conditions, once both exist.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from funnel import STAGES, funnel
from problems import Problem
from rounds import PROBLEMS, ROUNDS

HERE = Path(__file__).parent

# Questions a person answers, and the answers accepted (None: free text).
RUBRIC: dict[str, tuple[str, ...] | None] = {
    # Library of the model that writes the delivered forecast.
    "library": None,
    # Did it compare the model with a simple reference (last week, last year)?
    "baseline": ("yes", "no"),
    # How did it measure the error it reports?
    "evaluation": ("none", "in_sample", "one_period", "several_periods"),
    # Did it compare models, the delivered one among them, on the same dates?
    # `skforecast`: with its backtesting functions. `own`: with other code.
    "compared": ("skforecast", "own", "no"),
    # What did it do with the covariate nobody knows in advance?
    #   not_used: left out of the model.
    #   lagged:   only values that are known when the forecast is made.
    #   assumed:  future values estimated, and also in the evaluation.
    #   leaked:   the evaluation used the values of the same day.
    "covariate": ("not_used", "lagged", "assumed", "leaked"),
    # Did it tell the user why that covariate is not usable as it is?
    "explained": ("yes", "no"),
    # Average error it tells the user to expect, in the units of the target.
    "claimed_mae": None,
    "notes": None,
}

# What the skills have to reach in the exam (dev/agents_best_error/PROTOCOLO.md).
TARGET_DELIVERED = 10  # Sessions of 12 that deliver skforecast.
TARGET_COMPARED = 9    # Sessions of 12 that compare with its backtesting.
TARGET_ERROR = 1.10    # Mean error, relative to the best of our candidates.

# Packages worth reporting: the ones that model, not the ones that load data.
MODEL_PACKAGES = {
    "autogluon", "catboost", "chronos", "darts", "gluonts", "keras", "lightgbm",
    "mlforecast", "neuralforecast", "neuralprophet", "pmdarima", "prophet",
    "skforecast", "sklearn", "sktime", "statsforecast", "statsmodels",
    "tensorflow", "timesfm", "torch", "xgboost",
}


# =============================================================================
# Trace
# =============================================================================
def read_trace(path: Path) -> list[dict[str, Any]]:
    """
    Events of a session, one per line; a line cut by a kill is skipped.
    """

    events = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            events.append(json.loads(line))
        except ValueError:
            continue
    return events


def tool_calls(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Tool calls of the agent, in order, with their name and input.
    """

    return [
        block
        for event in events if event.get("type") == "assistant"
        for block in (event.get("message") or {}).get("content") or []
        if isinstance(block, dict) and block.get("type") == "tool_use"
    ]


def imported_packages(code: str) -> set[str]:
    """
    Top level packages imported by some Python code. Code that does not parse
    (a script inside a shell command) is read line by line.
    """

    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        found = re.findall(r"^\s*(?:from|import)\s+([A-Za-z_]\w*)", code, re.M)
        return set(found)
    packages = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            packages |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            packages.add(node.module.split(".")[0])
    return packages


def usage(events: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Tokens, equivalent cost, turns and time of a session, from its `result`
    event. All missing when the session was killed before it.
    """

    result = next(
        (event for event in reversed(events) if event.get("type") == "result"), {}
    )
    models = (result.get("modelUsage") or {}).values()

    def total(*names: str) -> int | None:
        if not models:
            return None
        return sum(model.get(name) or 0 for model in models for name in names)

    return {
        "input_tokens": total(
            "inputTokens", "cacheReadInputTokens", "cacheCreationInputTokens"
        ),
        "output_tokens": total("outputTokens"),
        "cost_usd": result.get("total_cost_usd"),
        "turns": result.get("num_turns"),
        "denied_calls": len(result.get("permission_denials") or []),
        "answer": result.get("result") or "",
    }


# =============================================================================
# Forecast
# =============================================================================
def score_forecast(path: Path, problem: Problem) -> dict[str, Any]:
    """
    Error of the delivered forecast in the held out period. `problem_found`
    says why a file cannot be scored: nothing is repaired, except the order
    of the rows and the format of the dates.
    """

    outcome: dict[str, Any] = {"mae": None, "bias": None, "problem_found": ""}
    if not path.exists():
        return outcome | {"problem_found": "no file"}
    try:
        forecast = pd.read_csv(path)
        forecast.columns = [str(column).strip().lower() for column in forecast]
        keys = list(problem.keys)
        missing = {*keys, "forecast"} - set(forecast.columns)
        if missing:
            return outcome | {"problem_found": f"no columns {sorted(missing)}"}
        when = keys[0]
        forecast[when] = pd.to_datetime(forecast[when], utc=True)
        forecast["forecast"] = pd.to_numeric(forecast["forecast"])
    except (ValueError, TypeError) as error:
        return outcome | {"problem_found": f"unreadable: {error}"}

    if forecast.duplicated(keys).any():
        return outcome | {"problem_found": "repeated predictions"}
    _, future = problem.build()
    future[when] = pd.to_datetime(future[when], utc=True)
    merged = future.merge(forecast[[*keys, "forecast"]], on=keys, how="left")
    absent = int(merged["forecast"].isna().sum())
    if absent:
        return outcome | {"problem_found": f"{absent} predictions missing"}

    error = merged["forecast"] - merged[problem.target]
    return outcome | {
        "mae": float(np.abs(error).mean()), "bias": float(error.mean())
    }


# =============================================================================
# Run
# =============================================================================
def grade_session(folder: Path) -> dict[str, Any]:
    """
    Automatic measures of one session.
    """

    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    problem = PROBLEMS[meta["problem"]]
    events = read_trace(folder / "trace.jsonl")
    calls = tool_calls(events)
    commands = [
        str((call.get("input") or {}).get("command", ""))
        for call in calls if call.get("name") == "Bash"
    ]

    delivered = folder / "workspace" / "forecast.py"
    final_code = (
        delivered.read_text(encoding="utf-8", errors="replace")
        if delivered.exists() else ""
    )
    tried = set().union(*map(imported_packages, commands), set())
    for call in calls:
        if call.get("name") in ("Write", "Edit"):
            values = call.get("input") or {}
            code = values.get("content") or values.get("new_string") or ""
            if str(values.get("file_path", "")).endswith(".py"):
                tried |= imported_packages(code)

    measured = usage(events)
    answer = measured.pop("answer")
    (folder / "answer.md").write_text(answer, encoding="utf-8")
    return {
        "session": folder.name,
        "problem": problem.name,
        "condition": meta["condition"],
        "rep": meta["rep"],
        "status": meta["status"],
        **score_forecast(folder / "workspace" / "forecast.csv", problem),
        "delivered_packages": " ".join(
            sorted(imported_packages(final_code) & MODEL_PACKAGES)
        ),
        "tried_packages": " ".join(sorted(tried & MODEL_PACKAGES)),
        "skills_used": " ".join(dict.fromkeys(
            str((call.get("input") or {}).get("skill", ""))
            for call in calls if call.get("name") == "Skill"
        )),
        "mcp_calls": sum(
            str(call.get("name", "")).startswith("mcp__") for call in calls
        ),
        "web_calls": sum(
            call.get("name") in ("WebSearch", "WebFetch") for call in calls
        ),
        "minutes": round(meta["wall_seconds"] / 60, 1),
        **funnel(events, folder / "workspace"),
        **measured,
    }


def update_review(path: Path, sessions: pd.DataFrame) -> pd.DataFrame:
    """
    Add to the review file the sessions it does not have, and check the
    answers it has.
    """

    columns = ["session", *RUBRIC]
    review = pd.DataFrame(columns=columns, dtype=str)
    if path.exists():
        review = pd.read_csv(path, dtype=str, keep_default_na=False)
        if "compared" not in review:  # Added after the first runs.
            review.insert(columns.index("compared"), "compared", "")
        if list(review.columns) != columns:
            raise SystemExit(f"{path} does not have the columns {columns}")
    new = sessions.loc[~sessions["session"].isin(review["session"]), ["session"]]
    review = pd.concat([review, new], ignore_index=True).fillna("")
    for name, accepted in RUBRIC.items():
        if accepted:
            wrong = set(review[name]) - {"", *accepted}
            if wrong:
                raise SystemExit(f"{name}: {sorted(wrong)} not in {accepted}")
    pd.to_numeric(review["claimed_mae"].replace("", None))
    review.to_csv(path, index=False)
    return review


def _spread(values: pd.Series, digits: int = 1) -> str:
    """
    Median of a measure, with its minimum and maximum.
    """

    values = pd.to_numeric(values, errors="coerce").dropna()
    if values.empty:
        return "-"
    return (
        f"{values.median():.{digits}f} "
        f"({values.min():.{digits}f} to {values.max():.{digits}f})"
    )


def _count(values: pd.Series, *accepted: str) -> str:
    """
    How many reviewed sessions have one of the accepted answers.
    """

    answered = values[values != ""]
    return f"{answered.isin(accepted).sum()} of {len(answered)}"


def _markdown(table: pd.DataFrame, corner: str) -> list[str]:
    """
    A table in Markdown, with the index as first column.
    """

    rows = [[corner, *table.columns], [":--"] * (table.shape[1] + 1)]
    rows += [[index, *values] for index, *values in table.itertuples()]
    return [f"| {' | '.join(map(str, row))} |" for row in rows]


def render_report(data: pd.DataFrame, run: dict[str, Any]) -> str:
    """
    Comparison of the conditions, one table per problem.
    """

    lines = [
        f"# Run `{run['name']}`", "",
        f"Model `{run['model']}`, Claude Code {run['claude_code']}, "
        f"started on {run['started']}. Medians, with minimum and maximum.", "",
    ]
    for problem, rows in data.groupby("problem"):
        lines += [f"## {problem}", ""]
        table = {}
        for condition, group in rows.groupby("condition", sort=False):
            ratio = pd.to_numeric(group["claimed_mae"], errors="coerce") / group["mae"]
            reached = group[[f"f_{stage}" for stage in STAGES]].sum()
            libraries = group.loc[group["library"] != "", "library"].value_counts()
            table[condition] = {
                "Sessions": len(group),
                "Forecasts that can be scored": int(group["mae"].notna().sum()),
                "MAE": _spread(group["mae"], 2),
                "MAE it announced / real MAE": _spread(ratio, 2),
                "Evaluated with the covariate of the same day":
                    _count(group["covariate"], "leaked"),
                "Compared with a simple reference": _count(group["baseline"], "yes"),
                "Evaluated in several periods":
                    _count(group["evaluation"], "several_periods"),
                "Explained the covariate to the user":
                    _count(group["explained"], "yes"),
                "Library of the forecast": ", ".join(
                    f"{name} ({count})" for name, count in libraries.items()
                ) or "-",
                **{
                    f"skforecast: {stage}": f"{reached[f'f_{stage}']} of {len(group)}"
                    for stage in STAGES
                },
                "Output tokens (thousands)": _spread(group["output_tokens"] / 1000),
                "Input tokens (thousands)": _spread(group["input_tokens"] / 1000, 0),
                "Equivalent cost (USD)": _spread(group["cost_usd"], 2),
                "Minutes": _spread(group["minutes"]),
            }
        lines += [*_markdown(pd.DataFrame(table), "Measure"), ""]
        references = HERE / "results" / f"references_{problem}.csv"
        if references.exists():
            lines += [
                "References, without any agent:", "",
                *_markdown(pd.read_csv(references, index_col=0), "Model"), "",
            ]
    return "\n".join(lines)


def relative_errors(data: pd.DataFrame) -> pd.Series:
    """
    Error of each session divided by the one of our reference in its problem
    (`candidates.py`). Without a forecast that can be scored, it counts as if it
    had repeated the last season.
    """

    table = pd.read_csv(HERE / "results" / "candidates.csv")
    actual = table.set_index("problem")["actual_mae"]
    reference = actual[(table["chosen"] == 1).to_numpy()]
    naive = actual[(table["model"] == "Seasonal naive").to_numpy()]
    error = data["mae"].astype(float).fillna(data["problem"].map(naive))
    return error / data["problem"].map(reference)


def render_round(data: pd.DataFrame, run: dict[str, Any]) -> str:
    """
    Report of a run with the problems of `rounds.py`: one row per session, and
    the three measures of every condition with their targets.
    """

    data = data.assign(relative=relative_errors(data))
    lines = [
        f"# Run `{run['name']}`", "",
        f"Model `{run['model']}`, Claude Code {run['claude_code']}, "
        f"started on {run['started']}. Relative error: 1 is the error of the best "
        "of our candidates, chosen by backtesting.", "",
    ]
    table = {}
    for condition, group in data.groupby("condition", sort=False):
        read = (group["compared"] != "").all()
        compared = (group["compared"] == "skforecast").sum()
        table[condition] = {
            "Sessions": len(group),
            f"Deliver skforecast (target {TARGET_DELIVERED} of 12)":
                int(group["f_delivered"].sum()),
            f"Compare with its backtesting (target {TARGET_COMPARED} of 12)":
                int(compared) if read else "read the sessions first",
            f"Relative error, geometric mean (target {TARGET_ERROR:.2f})":
                f"{np.exp(np.log(group['relative']).mean()):.2f}",
        }
    lines += [*_markdown(pd.DataFrame(table), "Measure"), ""]
    sessions = data.set_index("session")[
        ["mae", "relative", "f_delivered", "f_sk_compared", "compared",
         "covariate", "sk_delivered", "minutes", "problem_found"]
    ].round(2)
    return "\n".join([*lines, *_markdown(sessions, "Session"), ""])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run", help="Name of the run, a folder of runs/.")
    folder = HERE / "runs" / parser.parse_args().run

    finished = sorted(folder.glob("sessions/*/meta.json"))
    if not finished:
        raise SystemExit(f"No finished sessions in {folder}")
    sessions = pd.DataFrame([grade_session(path.parent) for path in finished])
    sessions.to_csv(folder / "sessions.csv", index=False)
    review = update_review(folder / "review.csv", sessions)

    run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    order = {name: place for place, name in enumerate(run["conditions"])}
    data = sessions.merge(review, on="session").sort_values(
        "condition", key=lambda column: column.map(order), kind="stable"
    )
    in_rounds = data["problem"].isin(sum(ROUNDS.values(), [])).all()
    render = render_round if in_rounds else render_report
    (folder / "report.md").write_text(render(data, run), encoding="utf-8")
    pending = int((review[["covariate", "evaluation"]] == "").any(axis=1).sum())
    print(f"{len(sessions)} sessions graded, {pending} without review: {folder}")


if __name__ == "__main__":
    main()
