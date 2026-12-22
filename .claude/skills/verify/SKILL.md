---
name: verify
description: Definition of done for skforecast changes. Lints the changed files, runs only the tests affected by the change, and checks the AI context files, release notes and hooks when those areas changed. Use before reporting any code, test or docs change as finished, and before opening a pull request. Never runs the full test suite.
---

# Verify the current change

Run every step in order and report each result. Stop at the first failure, fix it, and start again from that step (from step 1 if the fix touches package code, tests or `pyproject.toml`). Never report the task as done with a failing step; if a failure is unrelated to the change, say so explicitly with the output.

Reuse: if step 1 prints `unchanged since the last green verify` and that verify ran in this session, report its result again instead of running steps 2 to 4, for example right before a commit or when opening the pull request after committing. The stamp compares the content of every non-ignored file, so a commit of the verified files keeps it valid and any edit invalidates it.

If step 1 prints `since the green verify of this session`, only docs, harness, `test_*.py` or other files that cannot change the result of the other tests were edited after that verify: run the steps for the files it lists, and report them together with the result of that verify, which still covers the rest of the branch.

## 0. How to run Python

- Local session: the SessionStart hook `session_start_local.py` puts the environment named by `SKFORECAST_PYTHON_ENV` (in `.claude/settings.local.json`) on `PATH`, so call `python` and `pytest` directly. If `python` is not found, say so, use `conda run -n <env>` and suggest setting that variable; do not search for environments.
- Cloud session (`CLAUDE_CODE_REMOTE=true`): `python` and `pytest` directly; the SessionStart hook already installed the package with the `test` extras and ruff, at the latest versions allowed by `pyproject.toml`. Minimum-version checks go in a separate environment (see "Python environment" in the contributor rules).

## 1. Scope

```bash
python .claude/skills/verify/affected.py
```

It lists the files changed on the branch (since the merge base with the release branch `X.Y.x`, plus uncommitted and untracked files), classifies them and prints the `lint`, `pytest` and `checks` commands that cover them, plus `notes` that need a decision. Out-of-scope paths (`dev/`, `benchmarks/`, `images/`, governance files) get nothing. If it prints `nothing to verify`, report that and stop.

## 2. Lint

Run the `lint` command (`ruff check <changed .py files>`). Fix the issues introduced by the change. Pre-existing findings in touched files are out of scope; do not fix them unless asked.

## 3. Affected tests

Run the `pytest` command once, sequentially, with `-q` (never `-n`, never the full suite). Do not rerun the method test files with `-x` first: that belongs to the iteration loop (see `.claude/rules/tests.md`), not to verify.

- Shared code (a `shared code` note: `skforecast/utils/`, `skforecast/base/`, `skforecast/model_selection/_utils.py`, `skforecast/preprocessing/`): also run the test folders of the callers whose behavior you changed, and list in the report the packages you did not run. If the change is broad enough to need the full suite, say so and let the user decide; do not launch it.
- A module with no tests by name runs the whole test folder of its package (`no tests by name` note). If it should map to specific tests, add it to `EXCEPTIONS` in `affected.py`.

## 4. Checks and notes

Run every command under `checks`. They cover:

- AI context sources, generated files or a package `__init__.py` (exports): follow the `ai-context-sync` skill when a public API changed, and run `python tools/ai/generate_ai_context_files.py --check`.
- Harness (`.claude/`): `python -m pytest .claude/hooks -q -p no:cacheprovider` for the hooks and `settings.json`, `.claude/skills` for the scripts of the skills, nothing for a rule or a `SKILL.md`, which no test reads: review them by reading (outside `testpaths`; never `pytest .claude`, which would collect the copies of the repository in `.claude/worktrees/`).
- Docs (`docs/`, `mkdocs.yml`, `README.md`, `tools/docs/hooks/`): `python tools/docs/hooks/page_meta.py`. A new page needs its search engine title and description in `tools/docs/hooks/page_meta.yml` (CI runs the same check on pull requests).
- Notebook runner (`tools/docs/execute_notebooks/`): `python -m pytest tools/docs/execute_notebooks -q -p no:cacheprovider` (outside `testpaths`), the tests of the tools that execute the notebooks and convert their progress bars.
- Published links checker (`tools/docs/check_published_links.py` or its test file): `python -m pytest tools/docs/test_check_published_links.py -q -p no:cacheprovider` (outside `testpaths`). The tests use a local server, not the network.
- Foundation models catalog (an adapter, `_model_info.py`, a reference `adapter-*.md` of the `foundation-forecasting` skill, `tools/docs/hooks/foundation_catalog.*`, its page, `docs/api/FoundationModel.md`, `docs/api/adapters/` or `mkdocs.yml`): `python tools/docs/hooks/foundation_catalog.py`, which checks that the docs page "Supported foundation models" can be rendered (an entry in `foundation_catalog.yml` and a reference per registered adapter) and that every adapter has its API page, listed in the `nav`.
- Notebooks: `execute_notebooks.py --check` on the saved outputs. If a notebook's code changed, re-execute only that notebook with `python tools/docs/execute_notebooks/execute_notebooks.py <path relative to docs/>` and check its log in `tools/docs/execute_notebooks/logs/` (exit code 1 means a failure). If it cannot be executed (slow, GPU, gated models), the `--check` result is the minimum.
- `tools/foundation_compat/`: `python tools/foundation_compat/run.py --adapter <entry> --level contract` for each entry of `adapters.toml` or `tests/contracts.py` that was added or modified. `run.py` installs the backend in its own environment (it needs `uv` and Python >= 3.11) and the `contract` level downloads no weights. The tests of that folder cannot be launched with `pytest` from here: they require `--backend` and the backend installed. When the adapter cannot be told from the changed files (`run.py`, `conftest.py`, the test files, or files given with `--files`), a note names the command and the entries of `adapters.toml` instead: choose at least one, and say which in the report. Without `--level contract` the smoke tests also run and download the weights: do it when the backend call of an adapter changed.

Then act on each note: `pyproject.toml` (propose the minimum versions run; the user decides on the full suite), `.github/` (review the workflows by reading), files with no automatic check, and a user-facing change with no entry in `docs/releases/releases.md` (follow the `release-note` skill).

## 5. Report

A short list: each step, the command, pass or fail, and the number of tests run. Mention anything skipped and why, including the packages not covered by the tests you ran.

When every step is green, record it for reuse with `python .claude/skills/verify/affected.py --stamp`. It refuses if package code, tests or `pyproject.toml` were edited after step 1 printed the plan (by you or by another session in the same checkout): run step 1 again and what it asks for.
