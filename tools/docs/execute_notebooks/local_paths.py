"""
Shorten the paths of the machine that ran a documentation notebook.

A notebook saved with its outputs keeps absolute paths of the machine that ran
it (user name, folders, conda environment) in three places, and all of them are
published with the documentation:

- The `Location` of the skforecast warning panels (text/html and text/plain
  outputs). A long path is wrapped in two or three lines of the panel.
- The warnings printed to stderr in the format of Python,
  `<path>:<line>: <Category>: <message>`.
- The `input_path` and `output_path` that papermill stores in the metadata.

This script rewrites them as short relative paths:

    /Users/me/skforecast/skforecast/utils/utils.py:42 -> skforecast/utils/utils.py:42
    /opt/conda/lib/python3.13/site-packages/sklearn/base.py:10 -> sklearn/base.py:10
    /tmp/ipykernel_3260/961589088.py:32 -> notebook cell:32
    /Users/me/skforecast/docs/faq/page.ipynb -> docs/faq/page.ipynb (papermill)

A relative path is not touched. An absolute path that no rule shortens is left
as it is and reported. Nothing else changes: the files are rewritten with their
original formatting, and running the script twice changes nothing.

The rules go by folder names only: any folder named `skforecast` is taken for
the repository or the package, also a conda environment with that exact name.

tools/docs/execute_notebooks/execute_notebooks.py applies it after executing each
notebook, and its `--check` lists the notebooks that still have such paths (for
example, a notebook run and saved by hand in Jupyter or VS Code).

Usage
-----
    python tools/docs/execute_notebooks/local_paths.py                  # all docs/ notebooks
    python tools/docs/execute_notebooks/local_paths.py docs/faq/x.ipynb # specific notebooks
    python tools/docs/execute_notebooks/local_paths.py --check          # exit 1 if any has local paths
"""

from __future__ import annotations

import argparse
import html
import json
import re
from functools import partial
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
# Start of an absolute path: POSIX root, Windows drive or UNC share.
ABSOLUTE = re.compile(r"(?:/|[A-Za-z]:[\\/]|\\\\)")
# File of a notebook cell, where the warnings that point to the user code are located.
KERNEL_FILE = re.compile(r"(?:^|/)ipykernel_\d+/[^/]+$")
# A line of the body of a rich panel: "│ content │", with the borders in ANSI
# codes (text/plain) or in <span> tags (text/html).
_MARKUP_OPEN = r"(?:\x1b\[[0-9;]*m|<span [^>]*>)?"
_MARKUP_CLOSE = r"(?:\x1b\[0m|</span>)?"
PANEL_LINE = re.compile(
    rf"^(?P<left>{_MARKUP_OPEN}│{_MARKUP_CLOSE} )(?P<content>.*) "
    rf"(?P<right>{_MARKUP_OPEN}│{_MARKUP_CLOSE})(?P<eol>\n?)$"
)
# Location of a warning in the format of Python: "<path>:<line>: <Category>: "
STDERR_WARNING = re.compile(rf"^({ABSOLUTE.pattern}[^\n]*?:\d+)(?=: \w+:)")


def _from_last(parts: list[str], folder: str, keep_folder: bool) -> str | None:
    """
    Path from the last folder of `parts` with that name (included or not), or
    None if no folder has it.
    """
    positions = [i for i, part in enumerate(parts[:-1]) if part == folder]
    if not positions:
        return None
    start = positions[-1] if keep_folder else positions[-1] + 1
    return "/".join(parts[start:])


def _shorten_location(location: str) -> str:
    """
    Short form of the location of a warning, `<path>:<line>`, or the same text
    if no rule applies.
    """
    path, _, lineno = location.rpartition(":")
    if not lineno.isdigit():
        path, lineno = location, ""
    path = path.replace("\\", "/")
    parts = path.split("/")
    if KERNEL_FILE.search(path):
        short = "notebook cell"
    else:
        short = _from_last(parts, "site-packages", keep_folder=False)
        if short is None:
            short = _from_last(parts, "skforecast", keep_folder=True)
    if short is None:
        return location
    return f"{short}:{lineno}" if lineno else short


def _shorten_docs_path(path: str) -> str:
    """
    Path of a notebook from the `docs` folder of the repository, or the same
    text if it is not inside one.
    """
    short = _from_last(path.replace("\\", "/").split("/"), "docs", keep_folder=True)
    return path if short is None else short


def _panel_content(line: str, is_html: bool) -> str | None:
    """Text between the borders of a line of a panel, or None if it is not one."""
    panel_line = PANEL_LINE.match(line)
    if panel_line is None:
        return None
    content = panel_line["content"]
    return html.unescape(content) if is_html else content


def _shorten_panels(
    lines: list[str], is_html: bool
) -> tuple[list[str], int, list[str]]:
    """
    Lines of an output with the absolute `Location` of each warning panel
    rewritten as a short path in a single line of the panel.

    The location is the text between `Location :` and `Suppress :`, the next
    field of the panel. rich wraps a long path at any character, so its lines
    are joined as they are. The new line is as wide as the `Suppress :` one.

    Returns the lines, the number of locations shortened and the absolute
    locations left (no rule shortens them, the short form does not fit, or the
    panel has no `Suppress :` line after them).
    """
    new_lines, shortened, left = [], 0, []
    i = 0
    while i < len(lines):
        content = _panel_content(lines[i], is_html)
        if content is None or not content.startswith("Location :"):
            new_lines.append(lines[i])
            i += 1
            continue

        pieces = [content.removeprefix("Location :").strip()]
        suppress = None
        end = i + 1
        while end < len(lines):
            piece = _panel_content(lines[end], is_html)
            if piece is None:
                break
            if piece.startswith("Suppress :"):
                suppress = piece
                break
            pieces.append(piece.strip())
            end += 1

        block = lines[i:end]
        i = end
        location = "".join(pieces)
        short = _shorten_location(location)
        new_content = f"Location : {short}"
        if not ABSOLUTE.match(location):
            new_lines.extend(block)
        elif suppress is None or short == location or len(new_content) > len(suppress):
            left.append(location)
            new_lines.extend(block)
        else:
            new_content = new_content.ljust(len(suppress))
            if is_html:
                new_content = html.escape(new_content, quote=False)
            borders = PANEL_LINE.match(block[0])
            new_lines.append(
                f"{borders['left']}{new_content} {borders['right']}{borders['eol']}"
            )
            shortened += 1

    return new_lines, shortened, left


def _shorten_stderr(lines: list[str]) -> tuple[list[str], int, list[str]]:
    """
    Lines of a stderr output with the absolute path of each warning shortened.

    Returns the lines, the number of paths shortened and the absolute paths
    left (no rule shortens them).
    """
    new_lines, shortened, left = [], 0, []
    for line in lines:
        warning = STDERR_WARNING.match(line)
        if warning is not None:
            location = warning[1]
            short = _shorten_location(location)
            if short == location:
                left.append(location)
            else:
                line = short + line[warning.end() :]
                shortened += 1
        new_lines.append(line)

    return new_lines, shortened, left


def _shorten_text(holder: dict, key: str, shorten_lines) -> tuple[int, list[str]]:
    """
    Shorten, in place, the paths of the text `holder[key]` (a str or a list of
    lines) with `shorten_lines` (`_shorten_panels` or `_shorten_stderr`).

    Returns the number of paths shortened and the absolute paths left.
    """
    text = holder[key]
    is_list = isinstance(text, list)
    lines = text if is_list else text.splitlines(keepends=True)
    lines, shortened, left = shorten_lines(lines)
    if shortened:
        holder[key] = lines if is_list else "".join(lines)

    return shortened, left


def shorten_paths(notebook: dict) -> tuple[int, list[str]]:
    """
    Shorten, in place, the local paths of a notebook loaded as a dict: the
    locations of the warning panels, the paths of the warnings in stderr and
    the paths in the papermill metadata.

    Returns the number of paths shortened and the absolute paths left.
    """
    results = []
    for cell in notebook.get("cells", []):
        for output in cell.get("outputs", []):
            if output.get("output_type") == "stream":
                if output.get("name") == "stderr":
                    results.append(_shorten_text(output, "text", _shorten_stderr))
                continue
            data = output.get("data", {})
            for mime in ("text/html", "text/plain"):
                if mime in data:
                    shorten_lines = partial(
                        _shorten_panels, is_html=mime == "text/html"
                    )
                    results.append(_shorten_text(data, mime, shorten_lines))
    shortened = sum(n_shortened for n_shortened, _ in results)
    left = [path for _, paths_left in results for path in paths_left]

    papermill = notebook.get("metadata", {}).get("papermill", {})
    for key in ("input_path", "output_path"):
        path = papermill.get(key)
        if not isinstance(path, str) or not ABSOLUTE.match(path):
            continue
        short = _shorten_docs_path(path)
        if short == path:
            left.append(path)
        else:
            papermill[key] = short
            shortened += 1

    return shortened, left


def shorten_notebook(path: Path) -> tuple[int, list[str]]:
    """
    Shorten the local paths of a notebook file.

    Returns the number of paths shortened and the absolute paths left. The
    file is only rewritten when a path is shortened.
    """
    raw = path.read_text(encoding="utf-8")
    notebook = json.loads(raw)
    shortened, left = shorten_paths(notebook)
    if shortened:
        trailing_newline = "\n" if raw.endswith("\n") else ""
        path.write_text(
            json.dumps(notebook, indent=1, ensure_ascii=False) + trailing_newline,
            encoding="utf-8",
        )

    return shortened, left


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("notebooks", nargs="*", type=Path, help="Notebooks to process.")
    parser.add_argument(
        "--check",
        action="store_true",
        help=(
            "Only list the notebooks with local paths (exit code 1 if any), "
            "do not modify."
        ),
    )
    args = parser.parse_args()

    notebooks = args.notebooks or sorted((REPO_ROOT / "docs").rglob("*.ipynb"))
    if args.check:
        found = 0
        for path in notebooks:
            shortened, left = shorten_paths(
                json.loads(path.read_text(encoding="utf-8"))
            )
            if shortened or left:
                print(f"{path}: {shortened + len(left)} local path(s)")
                found += 1
        if found:
            raise SystemExit(
                f"{found} notebook(s) with local paths. Shorten them with: "
                "python tools/docs/execute_notebooks/local_paths.py (it lists the "
                "paths it cannot shorten, which need a new rule)"
            )
        print("No notebook contains local paths.")
        return

    total_shortened = total_left = 0
    for path in notebooks:
        shortened, left = shorten_notebook(path)
        if shortened or left:
            print(f"{path}: {shortened} shortened, {len(left)} left")
        for local_path in left:
            print(f"    not shortened: {local_path}")
        total_shortened += shortened
        total_left += len(left)
    print(f"Local paths shortened: {total_shortened}, left: {total_left}")


if __name__ == "__main__":
    main()
