"""
Tests of affected.py (scope of the verify skill). Run them with
`python -m pytest .claude/hooks .claude/skills -q -p no:cacheprovider`.
"""

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

SKILL_DIR = Path(__file__).parent
PROJECT_DIR = SKILL_DIR.parent.parent.parent

sys.path.insert(0, str(SKILL_DIR))
try:
    import affected
finally:
    sys.path.remove(str(SKILL_DIR))


@pytest.mark.parametrize(
    "path, category",
    [
        ("dev/scratch.py", "out_of_scope"),
        ("benchmarks/run_benchmarks.py", "out_of_scope"),
        ("CITATION.cff", "out_of_scope"),
        ("skforecast/recursive/_forecaster_recursive.py", "package"),
        ("skforecast/recursive/tests/tests_forecaster_recursive/test_fit.py", "tests"),
        ("tests/test_skforecast_version.py", "tests"),
        ("docs/user_guides/backtesting.ipynb", "notebooks"),
        ("docs/user_guides/index.md", "docs"),
        ("README.md", "docs"),
        ("mkdocs.yml", "docs"),
        ("docs/llms-full.txt", "ai_context"),
        ("tools/ai/llms-base.txt", "ai_context"),
        ("skills/feature-selection/SKILL.md", "ai_context"),
        ("CLAUDE.md", "ai_context"),
        (".claude/hooks/ruff_check.py", "harness"),
        ("tools/docs/hooks/page_meta.yml", "docs_hooks"),
        ("tools/docs/execute_notebooks/static_widgets.py", "docs_runner"),
        ("tools/docs/check_published_links.py", "docs_links"),
        ("tools/docs/test_check_published_links.py", "docs_links"),
        ("tools/foundation_compat/run.py", "foundation_compat"),
        ("pyproject.toml", "deps"),
        (".github/workflows/unit-tests.yml", "ci"),
        ("tools/check_case_in_file_names.py", "other"),
    ],
)
def test_classify(path, category):
    assert affected.classify(path) == category


@pytest.mark.parametrize(
    "module, expected",
    [
        ("skforecast/recursive/_forecaster_recursive.py",
         "skforecast/recursive/tests/tests_forecaster_recursive"),
        ("skforecast/utils/utils.py", "skforecast/utils/tests/tests_utils"),
        ("skforecast/stats/arima/_auto_arima.py",
         "skforecast/stats/arima/tests/test_auto_arima.py"),
        ("skforecast/experimental/_splitter.py",
         "skforecast/experimental/tests/test_splitter.py"),
        ("skforecast/foundation/_adapters/_chronos.py",
         "skforecast/foundation/tests/tests_foundation_models"),
        ("skforecast/foundation/_adapters/__init__.py",
         "skforecast/foundation/tests/tests_foundation_models"),
        ("skforecast/stats/seasonal/_differencing.py",
         "skforecast/stats/seasonal/tests/test_seasonal.py"),
        ("skforecast/__init__.py", "tests/test_skforecast_version.py"),
    ],
)
def test_tests_for_module(module, expected):
    assert affected.tests_for_module(module, str(PROJECT_DIR)) == (expected, "")


def test_every_package_module_maps_to_existing_tests():
    """Catches new modules whose tests break the naming convention."""
    files = subprocess.run(
        ["git", "ls-files", "skforecast/*.py"],
        cwd=PROJECT_DIR, capture_output=True, text=True, check=True
    ).stdout.split()
    unmapped = []
    for path in files:
        if "/tests/" in path or path.endswith("/__init__.py"):
            continue
        test_path, flag = affected.tests_for_module(path, str(PROJECT_DIR))
        assert test_path is None or (PROJECT_DIR / test_path).exists(), path
        if flag:
            unmapped.append(path)
    # Add the module to EXCEPTIONS (or here, if it truly has no tests).
    assert unmapped == ["skforecast/experimental/_experimental.py"]


def test_build_plan_nothing_to_verify_when_only_out_of_scope_files():
    plan = affected.build_plan(["dev/scratch.py", "benchmarks/x.py"], str(PROJECT_DIR))
    assert plan["nothing_to_verify"]
    assert plan["lint"] == []
    assert affected.format_plan(plan, "files given").endswith("nothing to verify")


def test_build_plan_shows_the_check_of_an_out_of_scope_file():
    path = "benchmarks/foundation_models/results/summary_static.csv"
    plan = affected.build_plan([path], str(PROJECT_DIR))
    text = affected.format_plan(plan, "files given")
    assert not plan["nothing_to_verify"]
    assert affected.CHECKS["foundation_benchmark"] in text
    assert "nothing to verify" not in text


@pytest.mark.parametrize(
    "files, folders",
    [
        ([".claude/rules/docs.md"], None),
        ([".claude/skills/verify/SKILL.md", ".claude/rules/tests.md"], None),
        ([".claude/hooks/push_guard.py"], ".claude/hooks"),
        ([".claude/settings.json", ".claude/rules/docs.md"], ".claude/hooks"),
        ([".claude/skills/verify/affected.py"], ".claude/skills"),
        ([".claude/skills/verify/affected.py", ".claude/hooks/test_hooks.py"],
         ".claude/hooks .claude/skills"),
    ],
    ids=["rule", "skill-md", "hook", "settings", "skill-script", "both"],
)
def test_build_plan_harness_tests_only_for_files_they_cover(files, folders):
    plan = affected.build_plan(files, str(PROJECT_DIR))
    expected = [
        f"python -m pytest {folders} -q -p no:cacheprovider"
    ] if folders else []
    assert plan["checks"] == expected


def test_build_plan_runs_each_test_once():
    folder = "skforecast/recursive/tests/tests_forecaster_recursive"
    plan = affected.build_plan(
        [
            "skforecast/recursive/_forecaster_recursive.py",
            f"{folder}/test_fit.py",
            f"{folder}/test_predict.py",
            "dev/scratch.py",
        ],
        str(PROJECT_DIR),
    )
    assert plan["pytest"] == [folder]
    assert "dev/scratch.py" not in plan["lint"]


def test_build_plan_checks_by_category():
    plan = affected.build_plan(
        [
            "skforecast/recursive/__init__.py",
            ".claude/hooks/ruff_check.py",
            "docs/user_guides/backtesting.ipynb",
            "tools/docs/execute_notebooks/static_widgets.py",
            "tools/docs/check_published_links.py",
            "pyproject.toml",
        ],
        str(PROJECT_DIR),
    )
    checks = "\n".join(plan["checks"])
    assert "pytest tools/docs/execute_notebooks" in checks
    assert "pytest tools/docs/test_check_published_links.py" in checks
    assert "generate_ai_context_files.py --check" in checks
    assert "pytest .claude/hooks -q" in checks
    assert "page_meta.py" in checks
    # The notebook runner takes paths relative to docs/.
    assert "execute_notebooks.py --check user_guides/backtesting.ipynb" in checks
    assert any("pyproject.toml" in note for note in plan["notes"])
    assert any("release-note" in note for note in plan["notes"])


@pytest.mark.parametrize(
    "path, expected",
    [
        ("skforecast/foundation/_adapters/_chronos.py", True),
        ("skills/foundation-forecasting/references/adapter-chronos.md", True),
        ("tools/docs/hooks/foundation_catalog.yml", True),
        ("docs/user_guides/foundation-models-catalog.md", True),
        ("docs/api/adapters/chronos.md", True),
        ("docs/api/FoundationModel.md", True),
        ("mkdocs.yml", True),
        ("docs/api/ForecasterFoundation.md", False),
        ("skills/foundation-forecasting/SKILL.md", False),
        ("tools/docs/hooks/page_meta.yml", False),
    ],
)
def test_build_plan_checks_foundation_catalog(path, expected):
    plan = affected.build_plan([path], str(PROJECT_DIR))
    assert any("foundation_catalog.py" in c for c in plan["checks"]) == expected


@pytest.mark.parametrize(
    "path, expected",
    [
        ("benchmarks/foundation_models/results/summary_static.csv", True),
        ("tools/docs/hooks/foundation_benchmark.py", True),
        ("docs/user_guides/foundation-models-benchmark.md", True),
        ("skforecast/foundation/_adapters/_chronos.py", True),
        ("benchmarks/foundation_models/benchmark.py", False),
        ("docs/user_guides/foundation-forecasting-models.ipynb", False),
    ],
)
def test_build_plan_checks_foundation_benchmark(path, expected):
    plan = affected.build_plan([path], str(PROJECT_DIR))
    assert any("foundation_benchmark.py" in c for c in plan["checks"]) == expected


def test_build_plan_flags_shared_code():
    plan = affected.build_plan(["skforecast/utils/utils.py"], str(PROJECT_DIR))
    assert plan["pytest"] == ["skforecast/utils/tests/tests_utils"]
    assert any("shared code" in note for note in plan["notes"])


def git(args, cwd):
    subprocess.run(
        ["git", "-c", "user.name=Test", "-c", "user.email=test@example.com"] + args,
        cwd=cwd, check=True, capture_output=True,
    )


def test_changed_files_since_release_branch(tmp_path):
    (tmp_path / "skforecast").mkdir()
    (tmp_path / "skforecast" / "__init__.py").write_text('__version__ = "1.2.0"\n')
    (tmp_path / "a.py").write_text("a = 1\n")
    git(["init", "-q", "-b", "1.2.x"], tmp_path)
    git(["add", "."], tmp_path)
    git(["commit", "-q", "-m", "base"], tmp_path)
    git(["switch", "-q", "-c", "feature"], tmp_path)
    (tmp_path / "committed.py").write_text("b = 1\n")
    git(["add", "committed.py"], tmp_path)
    git(["commit", "-q", "-m", "feature"], tmp_path)
    (tmp_path / "a.py").write_text("a = 2\n")
    (tmp_path / "untracked.py").write_text("c = 1\n")

    base_desc, files = affected.changed_files(str(tmp_path))
    assert base_desc == "merge base with 1.2.x"
    assert files == ["a.py", "committed.py", "untracked.py"]


def test_changed_files_on_release_branch_with_unpushed_commits(tmp_path):
    origin, clone = tmp_path / "origin", tmp_path / "clone"
    origin.mkdir()
    (origin / "skforecast").mkdir()
    (origin / "skforecast" / "__init__.py").write_text('__version__ = "1.2.0"\n')
    git(["init", "-q", "-b", "1.2.x"], origin)
    git(["add", "."], origin)
    git(["commit", "-q", "-m", "base"], origin)
    git(["clone", "-q", str(origin), str(clone)], tmp_path)
    (clone / "unpushed.py").write_text("a = 1\n")
    git(["add", "unpushed.py"], clone)
    git(["commit", "-q", "-m", "not pushed"], clone)

    base_desc, files = affected.changed_files(str(clone))
    assert base_desc == "merge base with origin/1.2.x"
    assert files == ["unpushed.py"]


def make_repo(path):
    (path / "a.py").write_text("a = 1\n")
    git(["init", "-q", "-b", "main"], path)
    git(["add", "."], path)
    git(["commit", "-q", "-m", "base"], path)


def test_stamp_survives_a_commit_of_the_verified_files(tmp_path):
    make_repo(tmp_path)
    (tmp_path / "a.py").write_text("a = 2\n")
    (tmp_path / "new.py").write_text("b = 1\n")
    assert affected.matching_stamp(str(tmp_path)) is None
    assert affected.write_stamp(str(tmp_path)) is not None
    assert affected.matching_stamp(str(tmp_path)) is not None

    git(["add", "."], tmp_path)
    git(["commit", "-q", "-m", "verified change"], tmp_path)
    assert affected.matching_stamp(str(tmp_path)) is not None
    assert "new.py" not in git_status(tmp_path)  # The real index was committed.


def test_stamp_is_invalidated_by_any_change(tmp_path):
    make_repo(tmp_path)
    affected.write_stamp(str(tmp_path))
    (tmp_path / "untracked.py").write_text("b = 1\n")
    assert affected.matching_stamp(str(tmp_path)) is None
    (tmp_path / "untracked.py").unlink()
    assert affected.matching_stamp(str(tmp_path)) is not None
    (tmp_path / "a.py").write_text("a = 3\n")
    assert affected.matching_stamp(str(tmp_path)) is None


def test_stamp_sees_an_edit_with_the_size_and_time_of_the_index(tmp_path):
    # A tracked file rewritten with the size and the modification time that the
    # index has for it: git only reads it again while the index is not newer
    # than the file, so the copy of the index must keep its modification time.
    past = int(time.time()) - 60
    (tmp_path / "a.py").write_text("a = 1\n")
    os.utime(tmp_path / "a.py", (past, past))
    git(["init", "-q", "-b", "main"], tmp_path)
    git(["config", "core.trustctime", "false"], tmp_path)  # utime cannot set it
    git(["add", "."], tmp_path)
    git(["commit", "-q", "-m", "base"], tmp_path)
    os.utime(tmp_path / ".git" / "index", (past, past))
    assert affected.write_stamp(str(tmp_path)) is not None

    (tmp_path / "a.py").write_text("a = 2\n")
    os.utime(tmp_path / "a.py", (past, past))
    assert affected.matching_stamp(str(tmp_path)) is None
    assert git_status(tmp_path) == " M a.py\n"


def test_stamp_does_not_touch_the_index(tmp_path):
    make_repo(tmp_path)
    (tmp_path / "a.py").write_text("a = 2\n")
    (tmp_path / "untracked.py").write_text("b = 1\n")
    before = git_status(tmp_path)
    affected.write_stamp(str(tmp_path))
    affected.matching_stamp(str(tmp_path))
    assert git_status(tmp_path) == before == " M a.py\n?? untracked.py\n"


PACKAGE_FILE = "skforecast/recursive/_forecaster_recursive.py"
FOLDER = "skforecast/recursive/tests/tests_forecaster_recursive"


@pytest.fixture
def verified_branch(tmp_path, monkeypatch, capsys):
    """
    A feature branch with a change in package code, already verified and stamped
    in this session. Returns the repository and a function that runs affected.py.
    """
    files = {
        "skforecast/__init__.py": '__version__ = "1.2.0"\n',
        PACKAGE_FILE: "a = 1\n",
        f"{FOLDER}/test_fit.py": "a = 1\n",
        f"{FOLDER}/fixtures.py": "a = 1\n",
        "docs/releases/releases.md": "notes\n",
        "pyproject.toml": "a = 1\n",
    }
    for name, text in files.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    git(["init", "-q", "-b", "1.2.x"], tmp_path)
    git(["add", "."], tmp_path)
    git(["commit", "-q", "-m", "base"], tmp_path)
    git(["switch", "-q", "-c", "feature"], tmp_path)
    (tmp_path / PACKAGE_FILE).write_text("a = 2\n")
    git(["commit", "-q", "-am", "feature"], tmp_path)
    monkeypatch.setenv(affected.SESSION_ENV_VAR, "session-1")

    def run(*args):
        code = affected.main(["--root", str(tmp_path), *args])
        return code, capsys.readouterr()

    assert f"pytest {FOLDER} -q" in run()[1].out
    assert run("--stamp")[0] == 0
    return tmp_path, run


def test_scope_after_a_green_verify_is_only_what_changed(verified_branch):
    repo, run = verified_branch
    (repo / "docs/releases/releases.md").write_text("more notes\n")
    out = run()[1].out
    assert "since the green verify of this session" in out
    assert "1 files, is already verified" in out
    assert "page_meta.py" in out
    assert "pytest" not in out and PACKAGE_FILE not in out

    # It also holds once the edit is committed, until it is verified and stamped.
    git(["commit", "-q", "-am", "notes"], repo)
    assert "since the green verify of this session" in run()[1].out
    assert run("--stamp")[0] == 0
    assert "unchanged since the last green verify" in run()[1].out


def test_scope_after_a_green_verify_runs_an_edited_test_file(verified_branch):
    repo, run = verified_branch
    (repo / FOLDER / "test_fit.py").write_text("a = 2\n")
    assert f"pytest {FOLDER}/test_fit.py -q" in run()[1].out


@pytest.mark.parametrize(
    "path", [PACKAGE_FILE, "skforecast/new.py", f"{FOLDER}/fixtures.py", "pyproject.toml"]
)
def test_scope_is_the_whole_branch_when_other_tests_can_change(verified_branch, path):
    repo, run = verified_branch
    (repo / path).write_text("a = 3\n")
    out = run()[1].out
    assert "merge base with 1.2.x" in out
    assert f"pytest {FOLDER} -q" in out


@pytest.mark.parametrize("session", ["session-2", None])
def test_scope_is_the_whole_branch_in_another_session(
    verified_branch, monkeypatch, session
):
    repo, run = verified_branch
    if session:
        monkeypatch.setenv(affected.SESSION_ENV_VAR, session)
    else:
        monkeypatch.delenv(affected.SESSION_ENV_VAR)
    (repo / "docs/releases/releases.md").write_text("more notes\n")
    assert f"pytest {FOLDER} -q" in run()[1].out


def test_scope_is_the_whole_branch_after_merging_the_release_branch(verified_branch):
    repo, run = verified_branch
    git(["switch", "-q", "1.2.x"], repo)
    (repo / "docs/new.md").write_text("new\n")
    git(["add", "."], repo)
    git(["commit", "-q", "-m", "other work"], repo)
    git(["switch", "-q", "feature"], repo)
    git(["merge", "-q", "--no-edit", "1.2.x"], repo)
    assert f"pytest {FOLDER} -q" in run()[1].out


def test_stamp_refused_for_code_edited_after_the_plan(verified_branch, monkeypatch):
    repo, run = verified_branch
    run()
    (repo / PACKAGE_FILE).write_text("a = 4\n")
    code, captured = run("--stamp")
    assert code == 1
    assert PACKAGE_FILE in captured.err
    run()
    assert run("--stamp")[0] == 0

    # The plan printed by another session says nothing about this one.
    monkeypatch.setenv(affected.SESSION_ENV_VAR, "session-2")
    assert run("--stamp")[0] == 1


def git_status(path):
    return subprocess.run(
        ["git", "status", "--short"], cwd=path, capture_output=True, text=True,
        check=True,
    ).stdout


ADAPTERS_TOML = """\
# One table per environment.

[alpha]
adapter = "AlphaAdapter"
backend_package = "alpha"

[beta]
adapter = "BetaAdapter"
backend_package = "beta"
"""
CONTRACTS_PY = """\
BACKEND_CONTRACTS = {
    "alpha": [{"target": "alpha:Model.predict", "kwargs": ["horizon"]}],
    "beta": [{"target": "beta:Model.predict", "kwargs": ["horizon"]}],
}
"""
COMPAT = "tools/foundation_compat"


def make_compat_repo(path):
    (path / COMPAT / "tests").mkdir(parents=True)
    (path / COMPAT / "adapters.toml").write_text(ADAPTERS_TOML)
    (path / COMPAT / "tests" / "contracts.py").write_text(CONTRACTS_PY)
    (path / COMPAT / "tests" / "conftest.py").write_text("import pytest\n")
    (path / COMPAT / "run.py").write_text("print('run')\n")
    (path / COMPAT / "README.md").write_text("# Compatibility\n")
    make_repo(path)


def compat_command(adapter):
    return f"python {COMPAT}/run.py --adapter {adapter} --level contract"


def test_build_plan_foundation_compat_command_for_each_changed_entry(tmp_path):
    make_compat_repo(tmp_path)
    (tmp_path / COMPAT / "adapters.toml").write_text(
        ADAPTERS_TOML.replace('"beta"', '"beta[torch]>=2"')
    )
    (tmp_path / COMPAT / "tests" / "contracts.py").write_text(
        CONTRACTS_PY.replace('"alpha:Model.predict", "kwargs": ["horizon"]',
                             '"alpha:Model.predict", "kwargs": ["steps"]')
    )
    (tmp_path / COMPAT / "README.md").write_text("# Compatibility check\n")

    plan = affected.build_plan(
        [
            f"{COMPAT}/README.md",
            f"{COMPAT}/adapters.toml",
            f"{COMPAT}/tests/contracts.py",
        ],
        str(tmp_path),
        base="HEAD",
    )
    # One command per entry, in the order of adapters.toml, that runs as is.
    assert plan["checks"] == [compat_command("alpha"), compat_command("beta")]
    assert not any("cannot be told" in note for note in plan["notes"])
    assert any("smoke tests" in note for note in plan["notes"])


@pytest.mark.parametrize(
    "path, base",
    [
        (f"{COMPAT}/run.py", "HEAD"),
        (f"{COMPAT}/tests/conftest.py", "HEAD"),
        # Explicit files (`--files`): there is no base to compare the entries with.
        (f"{COMPAT}/adapters.toml", None),
    ],
)
def test_build_plan_foundation_compat_note_when_the_adapter_is_unknown(
    tmp_path, path, base
):
    make_compat_repo(tmp_path)
    plan = affected.build_plan([path], str(tmp_path), base=base)
    # A note that names the command and the entries, never a command that fails.
    assert plan["checks"] == []
    notes = [note for note in plan["notes"] if "cannot be told" in note]
    assert len(notes) == 1
    assert path in notes[0]
    assert "(alpha, beta)" in notes[0]
    assert f"`{compat_command('<entry>')}`" in notes[0]


def test_build_plan_foundation_compat_known_and_unknown_together(tmp_path):
    make_compat_repo(tmp_path)
    (tmp_path / COMPAT / "adapters.toml").write_text(
        ADAPTERS_TOML + '\n[gamma]\nadapter = "GammaAdapter"\n'
    )
    plan = affected.build_plan(
        [f"{COMPAT}/adapters.toml", f"{COMPAT}/run.py"], str(tmp_path), base="HEAD"
    )
    assert plan["checks"] == [compat_command("gamma")]
    assert any(
        "cannot be told" in note and f"{COMPAT}/run.py" in note
        and f"{COMPAT}/adapters.toml," not in note
        for note in plan["notes"]
    )


def test_build_plan_foundation_compat_nothing_to_run(tmp_path):
    # Documentation, comments and removed entries leave no adapter to check.
    make_compat_repo(tmp_path)
    (tmp_path / COMPAT / "adapters.toml").write_text(
        ADAPTERS_TOML.replace("# One table", "# Exactly one table")
    )
    (tmp_path / COMPAT / "tests" / "contracts.py").write_text(
        "\n".join(line for line in CONTRACTS_PY.splitlines() if "beta" not in line)
    )
    plan = affected.build_plan(
        [
            f"{COMPAT}/README.md",
            f"{COMPAT}/adapters.toml",
            f"{COMPAT}/tests/contracts.py",
        ],
        str(tmp_path),
        base="HEAD",
    )
    assert plan["checks"] == []
    assert plan["notes"] == []


def test_foundation_compat_parsers_read_the_files_of_this_repository():
    adapters = affected.toml_tables(
        (PROJECT_DIR / affected.COMPAT_ADAPTERS).read_text(encoding="utf-8")
    )
    contracts = affected.contract_entries(
        (PROJECT_DIR / affected.COMPAT_CONTRACTS).read_text(encoding="utf-8")
    )
    assert "chronos" in adapters and all(adapters.values())
    # Every environment has a contract, so a changed contract maps to a command.
    assert set(contracts) == set(adapters)


def test_foundation_compat_command_is_accepted_by_run_py():
    # `--help` exits with 0 only after the arguments before it are accepted,
    # without creating any environment: an unknown option, level or adapter
    # exits with 2.
    adapter = next(iter(affected.toml_tables(
        (PROJECT_DIR / affected.COMPAT_ADAPTERS).read_text(encoding="utf-8")
    )))
    command = affected.COMPAT_COMMAND.format(adapter=adapter).split()
    assert command[0] == "python"
    result = subprocess.run(
        [sys.executable, *command[1:], "--help"],
        cwd=PROJECT_DIR, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr


def test_main_with_files(capsys):
    code = affected.main(["--files", "dev/x.py", "--root", str(PROJECT_DIR)])
    assert code == 0
    assert "nothing to verify" in capsys.readouterr().out


def test_release_branch_of_this_repository():
    branch = affected.release_branch(str(PROJECT_DIR))
    assert branch is not None and branch.endswith(".x")
    assert os.path.exists(PROJECT_DIR / "skforecast" / "__init__.py")
