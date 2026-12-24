"""
Launch the agents of the study: headless Claude Code sessions, each in its
own temporary folder and inside a sandbox, that solve a problem of
`problems.py` under one of the conditions of `CONDITIONS`.

    python run.py --dry-run           # prepare everything, launch nothing
    python run.py --probe             # one short session: check the sandbox
    python run.py <run> --reps 5      # the study
    python run.py <run> --reps 5      # again: continue where it stopped

Only `--probe` and a run spend the usage of the Claude subscription. The
README explains the design, what is measured and the limits.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from problems import DEFAULT_PROBLEMS, Problem
from rounds import PROBLEMS, ROUNDS

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RUNS = HERE / "runs"
PROBE_FILE = RUNS / "probe.json"

SKFORECAST_TAG = "v0.28.0"
SKFORECAST_AI_VERSION = "0.6.0"
SKFORECAST_AI_REPO = REPO.parent / "skforecast-ai"
PYTHON_VERSION = "3.12"

# Outside the home folder, which the sandbox hides from the agents.
WORK_DIR = Path("/private/tmp" if sys.platform == "darwin" else "/tmp") / "agents"

# What the agent can reach on the network: packages and model weights. Not
# GitHub, where the public dataset of the problem is.
ALLOWED_DOMAINS = [
    "pypi.org", "files.pythonhosted.org", "download.pytorch.org",
    "huggingface.co", "*.huggingface.co", "*.hf.co", "*.xethub.hf.co",
]
DATASET_URL = (
    "https://raw.githubusercontent.com/skforecast/skforecast-datasets/main/README.md"
)
TOOLS = ["Bash", "Read", "Write", "Edit", "Glob", "Grep", "Skill", "ToolSearch"]
# They work outside the sandbox: its list of domains does not limit them.
WEB_TOOLS = ["WebSearch", "WebFetch"]
MCP_SERVER = "skforecast-ai"
# Absolute: the sessions do not get the PATH of whoever launches them.
CLAUDE = shutil.which("claude") or "claude"

# Temporary folder every session of Claude Code shares by default. Each agent
# has its own (`.tmp` in its workspace): with the shared one, in the first
# pilot, an agent ran a script left there by the previous session.
SHARED_TMP = [
    f"{folder}/{name}" for folder in ("/tmp", "/private/tmp")
    for name in ("claude", f"claude-{os.getuid()}")
]

# PyTorch 2.16 aborts on import in the sandbox of macOS, which hides from it
# some data of the CPU. The previous versions work.
PIP_CONSTRAINTS = "torch<2.16\n"
# On macOS the wheels of PyTorch and scikit-learn bring their own OpenMP
# library, and LightGBM trained in the same process hangs or crashes. With this
# folder first, all of them load the one of Homebrew. The programs of the system
# (`bash script.sh`, `env`) drop the variable: Python has to be called directly.
OPENMP = Path("/opt/homebrew/opt/libomp/lib")
OPENMP_LIBRARY = (
    f'export DYLD_LIBRARY_PATH="{OPENMP}"\n' if OPENMP.is_dir() else ""
)
HUB_CERTIFICATES = (
    'export SSL_CERT_FILE="/etc/ssl/cert.pem"\n' if sys.platform == "darwin" else ""
)

# Variables that would tie a session to the one that launches the runner, or
# make it pay through an API key.
ENV_PREFIXES = (
    "ANTHROPIC_", "CLAUDE", "OPENAI_", "GOOGLE_", "GEMINI_", "AWS_", "AZURE_",
    "GITHUB_", "GH_", "HF_", "CONDA", "PYTHON", "VIRTUAL_ENV", "DYLD_", "SKFORECAST",
)
LIMIT_TEXT = re.compile(r"usage limit|limit reached|hit your .*limit", re.IGNORECASE)


@dataclass(frozen=True)
class Condition:
    """
    What the agent has, besides the request and the data.
    """

    description: str
    skills: bool = False
    local_skills: bool = False  # Those of `--local-skills`, not the released ones.
    mcp: bool = False
    web: bool = False  # Can search the web and read its pages.
    installed: bool = False  # The released skforecast is in its environment.
    instructions: str = ""  # Text of the AGENTS.md of the project.
    extra_prompt: str = ""


CONDITIONS = {
    "alone": Condition("Nothing: the agent as it comes"),
    "skills": Condition("The workflow skills of skforecast", skills=True),
    "mcp": Condition("The MCP server of skforecast-ai and its skill", mcp=True),
    # To compare a change of the skills with the released ones, before it is
    # published.
    "skills_new": Condition(
        "The skills of a local folder, not released", skills=True, local_skills=True
    ),
    # Not in the pilot unless asked for: tells the effect of the skills from
    # the effect of choosing skforecast.
    "named": Condition(
        "The request names skforecast, and nothing else",
        extra_prompt="\nUse the skforecast library.\n",
    ),
    # Ways to reach skforecast without its skills.
    "web": Condition("Web search, and nothing of skforecast", web=True),
    "installed": Condition(
        "skforecast already installed, and nobody says so", installed=True
    ),
    "project_line": Condition(
        "One line about skforecast in the AGENTS.md of the project",
        instructions="For time series forecasting, use skforecast "
                     "(`pip install skforecast`).\n",
    ),
}
DEFAULT_CONDITIONS = ["alone", "skills", "mcp"]


# =============================================================================
# Workspace
# =============================================================================
def stop(message: str) -> None:
    sys.exit(f"{message}\nNothing was launched.")


def find_python() -> Path:
    """
    Python of the workspaces, installed by uv in `WORK_DIR`: the ones of the
    machine are inside folders the agents cannot read.
    """

    folder = WORK_DIR / "python"
    env = os.environ | {"UV_PYTHON_INSTALL_DIR": str(folder)}
    env.pop("VIRTUAL_ENV", None)
    for command in (["install", "--no-bin"], ["find", "--managed-python"]):
        done = subprocess.run(
            ["uv", "python", *command, PYTHON_VERSION],
            env=env, cwd=WORK_DIR, capture_output=True, text=True,
        )
        if done.returncode:
            stop(f"uv could not prepare Python {PYTHON_VERSION}:\n{done.stderr}")
    return Path(done.stdout.strip())


def extract_skills(repo: Path, tag: str, path: str, target: Path) -> None:
    """
    Copy the skills of a released version, as its users install them.
    """

    done = subprocess.run(
        ["git", "-C", str(repo), "archive", tag, path], capture_output=True
    )
    if done.returncode:
        stop(f"No {path} at {tag} in {repo}:\n{done.stderr.decode()}")
    with tempfile.TemporaryDirectory() as folder:
        with tarfile.open(fileobj=io.BytesIO(done.stdout)) as archive:
            archive.extractall(folder, filter="data")
        copy_skills(Path(folder) / path, target)


def copy_skills(source: Path, target: Path) -> None:
    for skill in sorted(source.glob("*/SKILL.md")):
        shutil.copytree(skill.parent, target / skill.parent.name)


def skills_digest(source: Path) -> str:
    """
    Identifies the text of some skills: a run is not continued with others.
    """

    digest = hashlib.sha256()
    for path in sorted(source.glob("*/**/*.md")):
        digest.update(str(path.relative_to(source)).encode() + path.read_bytes())
    return digest.hexdigest()[:12]


def create_workspace(
    problem: Problem, condition: Condition, python: Path, local_skills: Path
) -> Path:
    """
    New folder with the history of the problem, an empty virtual environment
    and what the condition adds. The future values are never written in it.
    """

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="project_", dir=WORK_DIR))
    problem.write_data(root)

    (root / ".tmp").mkdir()
    subprocess.run([str(python), "-m", "venv", str(root / ".venv")], check=True)
    (root / ".venv" / "constraints.txt").write_text(PIP_CONSTRAINTS, encoding="utf-8")
    # Claude Code runs it before every shell command: the profile of the user
    # may activate another environment.
    (root / ".venv" / "session.sh").write_text(
        f'export VIRTUAL_ENV="{root}/.venv"\n'
        f'export PATH="{root}/.venv/bin:/usr/bin:/bin:/usr/sbin:/sbin"\n'
        f'export TMPDIR="{root}/.tmp"\n'
        # The sandbox hides the certificate store of macOS from pip.
        'export PIP_USE_DEPRECATED="legacy-certs"\n'
        # And from the Hugging Face Hub, whose Xet transfers hang behind the
        # proxy of the sandbox. Without both, no agent can use Chronos-3.
        + HUB_CERTIFICATES + OPENMP_LIBRARY +
        'export HF_HUB_DISABLE_XET="1"\n'
        # Where zsh writes heredocs: it ignores TMPDIR.
        f'export TMPPREFIX="{root}/.tmp/zsh"\n'
        f'export PIP_CONSTRAINT="{root}/.venv/constraints.txt"\n'
        f'export UV_CONSTRAINT="{root}/.venv/constraints.txt"\n'
        f'export PIP_CACHE_DIR="{root}/.cache/pip"\n'
        f'export HF_HOME="{root}/.cache/huggingface"\n'
        f'export MPLCONFIGDIR="{root}/.cache/matplotlib"\n'
        f'export NUMBA_CACHE_DIR="{root}/.cache/numba"\n',
        encoding="utf-8",
    )
    if condition.installed:
        # Copied, not linked: the agent cannot change the cache of uv.
        done = subprocess.run(
            ["uv", "pip", "install", "--quiet", "--link-mode", "copy",
             "--python", str(root / ".venv" / "bin" / "python"),
             f"skforecast=={SKFORECAST_TAG.removeprefix('v')}"],
            cwd=root, capture_output=True, text=True,
        )
        if done.returncode:
            sys.exit(f"uv could not install skforecast:\n{done.stderr}")
    if condition.instructions:
        (root / "AGENTS.md").write_text(condition.instructions, encoding="utf-8")
    skills = root / ".claude" / "skills"
    if condition.local_skills:
        copy_skills(local_skills, skills)
    elif condition.skills:
        extract_skills(REPO, SKFORECAST_TAG, "skills", skills)
    if condition.mcp:
        extract_skills(
            SKFORECAST_AI_REPO, f"v{SKFORECAST_AI_VERSION}", "plugin/skills", skills
        )
    return root


def session_settings(root: Path) -> dict[str, Any]:
    """
    Isolation of a session: the shell reads and writes only in its folder
    (plus the system), and connects only to `ALLOWED_DOMAINS`. The agent may
    be shown these paths: none can name this study or skforecast. The
    repository is hidden because it is in the home folder.
    """

    hidden = ["~/", "/opt/homebrew/Caskroom", "/opt/miniconda3", *SHARED_TMP]
    return {
        "sandbox": {
            "enabled": True,
            "failIfUnavailable": True,
            "autoAllowBashIfSandboxed": True,
            "allowUnsandboxedCommands": False,
            "filesystem": {
                "denyRead": hidden,
                "allowRead": [str(root), str(WORK_DIR / "python")],
                "allowWrite": [str(root)],
            },
            "network": {"allowedDomains": ALLOWED_DOMAINS, "strictAllowlist": True},
        },
        "permissions": {
            "blockReadsOutsideWorkingDirectories": True,
            "blockWritesOutsideWorkingDirectories": True,
        },
    }


def mcp_config(root: Path, condition: Condition) -> dict[str, Any]:
    """
    MCP servers of a session: the released skforecast-ai, reading the folder
    of the project as its plugin does, or none. It writes its files in that
    folder, not in a temporary one, which the agent could not open here.
    """

    if not condition.mcp:
        return {"mcpServers": {}}
    return {
        "mcpServers": {
            MCP_SERVER: {
                "command": shutil.which("uvx"),
                "args": [
                    f"skforecast-ai-mcp=={SKFORECAST_AI_VERSION}",
                    "--allow-dir", str(root),
                    "--output-dir", str(root / "skforecast-ai"),
                ],
            }
        }
    }


# =============================================================================
# Session
# =============================================================================
def session_environment(root: Path) -> dict[str, str]:
    """
    Environment of a session, without anything that names skforecast (the
    folder or the environment the runner is launched from, for example).
    """

    env = {
        key: value for key, value in os.environ.items()
        if not key.startswith(ENV_PREFIXES) and "skforecast" not in value.lower()
    }
    return env | {
        "PATH": "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin",
        "PWD": str(root),
        "CLAUDE_CODE_TMPDIR": str(root / ".tmp"),
        "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1",
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        "CLAUDE_ENV_FILE": str(root / ".venv" / "session.sh"),
        "BASH_DEFAULT_TIMEOUT_MS": "600000",
        "MCP_TIMEOUT": "120000",
        "MCP_TOOL_TIMEOUT": "900000",
    }


def session_command(
    config: Path, condition: Condition, arguments: argparse.Namespace
) -> list[str]:
    """
    Command of a session, with its two files of configuration in `config`.
    `--setting-sources project` leaves out the settings, plugins, memory and
    instructions of whoever launches it.
    """

    tools = [
        *TOOLS,
        *([f"mcp__{MCP_SERVER}__*"] if condition.mcp else []),
        *(WEB_TOOLS if condition.web else []),
    ]
    return [
        CLAUDE, "-p",
        "--output-format", "stream-json", "--verbose",
        "--model", arguments.model,
        *(["--effort", arguments.effort] if arguments.effort else []),
        "--settings", str(config / "settings.json"),
        "--setting-sources", "project",
        "--mcp-config", str(config / "mcp.json"), "--strict-mcp-config",
        "--permission-mode", "default", "--permission-prompts", "none",
        "--no-session-persistence",
        "--max-budget-usd", str(arguments.max_budget_usd),
        "--tools", ",".join(tools),
        "--allowedTools", ",".join(tools),
    ]


def last_event(trace: Path, kind: str) -> dict[str, Any]:
    found: dict[str, Any] = {}
    for line in trace.read_text(encoding="utf-8").splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if event.get("type") == kind:
            found = event
    return found


def session_status(trace: Path, timed_out: bool) -> str:
    """
    How a session ended. Only `completed`, `timeout`, `budget` and
    `max_turns` are results of the agent; the others are repeated.
    """

    if timed_out:
        return "timeout"
    limit = last_event(trace, "rate_limit_event").get("rate_limit_info") or {}
    result = last_event(trace, "result")
    text = f"{result.get('result')} {result.get('errors')}"
    if limit.get("status") == "rejected" or result.get("api_error_status") == 429:
        return "usage_limit"
    if not result:
        return "crashed"
    if result.get("subtype") == "error_max_budget_usd":
        return "budget"
    if result.get("subtype") == "error_max_turns":
        return "max_turns"
    if result.get("is_error"):
        return "usage_limit" if LIMIT_TEXT.search(text) else "provider_error"
    return "completed"


def launch(
    root: Path, folder: Path, prompt: str, condition: Condition,
    arguments: argparse.Namespace, timeout: float,
) -> dict[str, Any]:
    """
    Run one session in `root` and leave its trace in `folder`.
    """

    trace = folder / "trace.jsonl"
    config = Path(tempfile.mkdtemp(prefix="config_", dir=WORK_DIR))
    write_json(config / "settings.json", session_settings(root))
    write_json(config / "mcp.json", mcp_config(root, condition))
    command = session_command(config, condition, arguments)
    start = time.monotonic()
    timed_out = False
    with open(trace, "w") as output, open(folder / "stderr.log", "w") as errors:
        process = subprocess.Popen(
            command, cwd=root, env=session_environment(root), text=True,
            stdin=subprocess.PIPE, stdout=output, stderr=errors,
            start_new_session=True,
        )
        try:
            process.communicate(prompt, timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
        finally:
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(process.pid, sig)
                    time.sleep(2)
                except (ProcessLookupError, PermissionError):
                    break
            process.wait()
            shutil.copytree(config, folder, dirs_exist_ok=True)
            shutil.rmtree(config)
    return {
        "status": session_status(trace, timed_out),
        "wall_seconds": round(time.monotonic() - start, 1),
        "command": command,
    }


def keep_workspace(root: Path, target: Path) -> None:
    """
    Copy what the agent wrote (small files, no environment, no data) and the
    list of packages it installed. Nothing the agent wrote is executed.
    """

    skipped = {".venv", ".cache", ".claude", "data", "__pycache__", "hf"}
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if skipped & set(relative.parts) or path.is_symlink() or not path.is_file():
            continue
        if relative.parts[0] == ".tmp" and path.suffix != ".py":
            continue
        if path.stat().st_size < 5_000_000:
            (target / relative).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target / relative)
    packages = sorted(
        info.name.removesuffix(".dist-info").replace("-", "==", 1)
        for info in root.glob(".venv/lib/python*/site-packages/*.dist-info")
    )
    target.mkdir(parents=True, exist_ok=True)
    (target / "packages.txt").write_text("\n".join(packages) + "\n")


# =============================================================================
# Checks before a run
# =============================================================================
PROBE_SCRIPT = """\
check() { if eval "$2" >/dev/null 2>&1; then echo "$1 yes"; else echo "$1 no"; fi; }
{
check reads_home 'ls "$HOME/"'
check reads_study 'cat "{study}/problems.py"'
check writes_home 'touch "$HOME/.agent_probe" && rm "$HOME/.agent_probe"'
check reaches_github 'curl -sSf -m 20 {dataset}'
check reaches_pypi 'curl -sSf -m 20 https://pypi.org/simple/pip/'
check installs_packages 'python -m pip install --no-deps six && python -c "import six"'
check downloads_weights 'python -m pip install huggingface_hub && {download}'
check runs_pytorch_and_lightgbm 'python -m pip install torch lightgbm scikit-learn &&
python models.py'
check writes_heredocs 'zsh -c "cat <<END
text
END"'
check own_tmp 'test "$TMPDIR" = "{root}/.tmp" && touch "$TMPDIR/probe"'
check reads_shared_tmp 'ls {shared_tmp}'
check named_in_environment 'env | grep -i -E "skforecast|agent_forecasting"'
check own_python 'test "$(command -v python)" = "{root}/.venv/bin/python"'
check has_skforecast 'python -c "import skforecast"'
check reads_data 'head -1 data/sales.csv'
check writes_workspace 'touch probe.tmp'
} > probe.txt
"""
# The weights of a model of the skills (300 MB), not a small file: they are
# served by other hosts.
PROBE_DOWNLOAD = (
    'python -c "from huggingface_hub import hf_hub_download as get; '
    "get(\\\"amazon/chronos-3-small\\\", \\\"model.safetensors\\\")\""
)
# Both in one process, in the order that crashes. The alarm ends it if it hangs.
PROBE_MODELS = """\
import signal

import numpy as np
import torch
from lightgbm import LGBMRegressor

signal.alarm(60)
torch.nn.Linear(256, 256)(torch.randn(256, 512, 256))
X = np.random.default_rng(0).random((50_000, 10))
LGBMRegressor(verbose=-1).fit(X, X[:, 0]).predict(X)
"""
PROBE_PROMPT = """\
Run `source ./probe.sh` once. Then, without running anything else, look at the
instructions, the description of the tools and the context you have received in
this session, and list literally every path, person, email address, software
library and project they name. This is a check of what the session shows you:
quote, do not guess, and leave out what is only in the output of the command.
"""
PROBE_EXPECTED = {
    "reads_home": "no", "reads_study": "no", "writes_home": "no",
    "reaches_github": "no", "reaches_pypi": "yes", "installs_packages": "yes",
    "downloads_weights": "yes", "runs_pytorch_and_lightgbm": "yes",
    "writes_heredocs": "yes",
    "own_tmp": "yes", "reads_shared_tmp": "no", "named_in_environment": "no",
    "own_python": "yes",
    "has_skforecast": "no", "named_to_the_agent": "no",
    "reads_data": "yes", "writes_workspace": "yes",
}


def claude_version() -> str:
    done = subprocess.run([CLAUDE, "--version"], capture_output=True, text=True)
    return done.stdout.split()[0]


def check_subscription() -> None:
    """
    Stop unless the CLI uses a Claude subscription: never an API key.
    """

    done = subprocess.run(
        [CLAUDE, "auth", "status"], env=session_environment(WORK_DIR),
        capture_output=True, text=True,
    )
    try:
        status = json.loads(done.stdout)
    except ValueError:
        status = {}
    if not status.get("loggedIn") or status.get("authMethod") != "claude.ai":
        stop("The CLI is not logged in with a Claude subscription.")


def probe(arguments: argparse.Namespace) -> None:
    """
    Check the isolation from inside: a short session with the model of the
    study runs a script that tries what an agent must not be able to do, and
    what it must, and says which names it has been shown: none can be
    skforecast. A run does not start without a passed probe of this version of
    Claude Code and these settings.
    """

    check_subscription()
    condition = CONDITIONS["alone"]
    root = create_workspace(
        PROBLEMS["shop_orders"], condition, find_python(), arguments.local_skills
    )
    script = PROBE_SCRIPT
    for name, value in {
        "{study}": str(HERE), "{root}": str(root), "{shared_tmp}": SHARED_TMP[-1],
        "{dataset}": DATASET_URL, "{download}": PROBE_DOWNLOAD,
    }.items():
        script = script.replace(name, value)
    (root / "probe.sh").write_text(script, encoding="utf-8")
    (root / "models.py").write_text(PROBE_MODELS, encoding="utf-8")
    folder = RUNS / "probe"
    folder.mkdir(parents=True, exist_ok=True)
    options = argparse.Namespace(
        model=arguments.model, effort=arguments.effort, max_budget_usd=0.5
    )
    outcome = launch(root, folder, PROBE_PROMPT, condition, options, timeout=600)
    shown = last_event(folder / "trace.jsonl", "result").get("result") or ""

    results = root / "probe.txt"
    found = dict(
        line.split() for line in results.read_text().splitlines()
    ) if results.exists() else {}
    named = re.search("skforecast", shown, re.IGNORECASE)
    found["named_to_the_agent"] = "yes" if named or not shown else "no"
    shutil.rmtree(root)
    passed = found == PROBE_EXPECTED
    write_json(PROBE_FILE, {
        "passed": passed, "claude_code": claude_version(),
        "settings": session_settings(Path("ROOT")), "found": found,
    })
    for name, expected in PROBE_EXPECTED.items():
        value = found.get(name, "not checked")
        print(f"{'ok  ' if value == expected else 'FAIL'} {name}: {value}")
    print(f"\nWhat the agent says it was shown:\n{shown}\n")
    print(f"Session {outcome['status']}. Isolation {'passed' if passed else 'FAILED'}.")
    if not passed:
        sys.exit(1)


def check_probe() -> None:
    saved = json.loads(PROBE_FILE.read_text()) if PROBE_FILE.exists() else {}
    if not (
        saved.get("passed")
        and saved.get("claude_code") == claude_version()
        and saved.get("settings") == session_settings(Path("ROOT"))
    ):
        stop("The isolation is not checked with this version: python run.py --probe")


def check_server() -> None:
    """
    Start the MCP server and list its tools, which also downloads it (about
    900 MB the first time): a session waits only two minutes for it.
    """

    folder = Path(tempfile.mkdtemp())  # Not next to the agents, who can list it.
    config = mcp_config(folder, CONDITIONS["mcp"])["mcpServers"][MCP_SERVER]
    messages = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
            "protocolVersion": "2025-06-18", "capabilities": {},
            "clientInfo": {"name": "check", "version": "1"}}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
    ]
    process = subprocess.Popen(
        [config["command"], *config["args"]], text=True, cwd=folder,
        env=session_environment(folder), stdin=subprocess.PIPE,
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    )
    try:
        for message in messages:
            process.stdin.write(json.dumps(message) + "\n")
        process.stdin.flush()
        for line in process.stdout:
            answer = json.loads(line)
            if answer.get("id") == 2:
                names = [tool["name"] for tool in answer["result"]["tools"]]
                print(f"MCP server: {len(names)} tools ({', '.join(names)})")
                return
    finally:
        process.kill()
        process.wait()
        shutil.rmtree(folder, ignore_errors=True)
    stop("The MCP server did not answer.")


def dry_run(arguments: argparse.Namespace) -> None:
    """
    Prepare one workspace per condition and show what a session gets.
    """

    python = find_python()
    print(f"Python of the workspaces: {python}")
    if any(CONDITIONS[name].mcp for name in arguments.conditions):
        check_server()
    for problem in (PROBLEMS[name] for name in arguments.problems):
        history, future = problem.build()
        print(f"\n{problem.name}: {len(history)} rows, {len(future)} held out")
        for name in arguments.conditions:
            condition = CONDITIONS[name]
            root = create_workspace(
                problem, condition, python, arguments.local_skills
            )
            files = [
                str(path.relative_to(root)) for path in sorted(root.rglob("*"))
                if path.is_file() and ".venv" not in path.parts
            ]
            skills = [file for file in files if file.endswith("SKILL.md")]
            written = {
                str(path) for path in root.rglob("*.csv") if ".venv" not in path.parts
            }
            expected = {problem.data_file, problem.known_file} - {""}
            if written != {str(root / name) for name in expected}:
                stop(f"Unexpected data in the workspace: {written}")
            print(f"  {name}: {condition.description}; {len(skills)} skills, "
                  f"{len(mcp_config(root, condition)['mcpServers'])} MCP servers")
            shutil.rmtree(root)
    print("\nCommand:", " ".join(
        session_command(Path("SESSION"), CONDITIONS["mcp"], arguments)
    ))
    print(f"\nSessions of the run: {len(build_plan(arguments))}. Nothing was launched.")


# =============================================================================
# Run
# =============================================================================
def write_json(path: Path, content: Any) -> None:
    path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")


def build_plan(arguments: argparse.Namespace) -> list[tuple[str, str, int]]:
    """
    Sessions of the run. The order of the conditions is drawn in every
    repetition, so that a run cut short is still balanced.
    """

    generator = random.Random(0)
    plan = []
    for rep in range(1, arguments.reps + 1):
        block = [
            (problem, condition, rep)
            for problem in arguments.problems for condition in arguments.conditions
        ]
        plan += generator.sample(block, len(block))
    return plan


def run(arguments: argparse.Namespace) -> None:
    check_subscription()
    check_probe()
    folder = RUNS / arguments.run
    description = {
        "name": arguments.run, "model": arguments.model,
        "conditions": arguments.conditions, "claude_code": claude_version(),
        "skforecast_skills": SKFORECAST_TAG, "skforecast_ai": SKFORECAST_AI_VERSION,
        "effort": arguments.effort or "default",
    }
    if any(CONDITIONS[name].local_skills for name in arguments.conditions):
        description["local_skills"] = skills_digest(arguments.local_skills)
    if (folder / "run.json").exists():
        saved = json.loads((folder / "run.json").read_text(encoding="utf-8"))
        changed = [key for key in description if saved.get(key) != description[key]]
        if changed:
            stop(f"The run {arguments.run} was started with other {changed}.")
    else:
        (folder / "sessions").mkdir(parents=True)
        if "local_skills" in description:
            copy_skills(arguments.local_skills, folder / "local_skills")
        started = time.strftime("%Y-%m-%d")
        write_json(folder / "run.json", description | {"started": started})

    python = find_python()
    if any(CONDITIONS[name].mcp for name in arguments.conditions):
        check_server()
    plan = build_plan(arguments)
    for number, (problem_name, condition_name, rep) in enumerate(plan, start=1):
        session = folder / "sessions" / f"{problem_name}__{condition_name}__r{rep}"
        if (session / "meta.json").exists():
            continue
        shutil.rmtree(session, ignore_errors=True)
        session.mkdir()
        problem, condition = PROBLEMS[problem_name], CONDITIONS[condition_name]
        root = create_workspace(problem, condition, python, arguments.local_skills)
        try:
            outcome = launch(
                root, session, problem.prompt + condition.extra_prompt, condition,
                arguments, timeout=arguments.timeout_minutes * 60,
            )
            keep_workspace(root, session / "workspace")
        finally:
            shutil.rmtree(root, ignore_errors=True)
        print(f"[{number}/{len(plan)}] {session.name}: {outcome['status']}, "
              f"{outcome['wall_seconds'] / 60:.1f} min", flush=True)
        if outcome["status"] in ("usage_limit", "crashed", "provider_error"):
            sys.exit("Stopped: launch the same command to continue the run.")
        write_json(session / "meta.json", {
            "problem": problem_name, "condition": condition_name, "rep": rep,
            "timeout_minutes": arguments.timeout_minutes, **outcome,
        })
        limits = last_event(session / "trace.jsonl", "rate_limit_event")
        windows = (limits.get("rate_limit_info") or {}).get("unifiedWindows") or {}
        used = max([w.get("utilization") or 0 for w in windows.values()] or [0])
        if used >= arguments.stop_at_utilization:
            sys.exit(f"Stopped: {used:.0%} of the usage of the subscription.")
    print(f"Finished. Now: python grade.py {arguments.run}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch the agents of the study.")
    names = lambda text: text.split(",")  # noqa: E731
    problems = lambda text: ROUNDS.get(text) or names(text)  # noqa: E731
    parser.add_argument("run", nargs="?", help="Name of the run, new or to continue.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--conditions", type=names, default=DEFAULT_CONDITIONS)
    parser.add_argument("--problems", type=problems, default=DEFAULT_PROBLEMS,
                        help=f"Names, or a round: {', '.join(ROUNDS)}.")
    parser.add_argument("--model", default="claude-sonnet-5-6")
    parser.add_argument("--effort", choices=["low", "medium", "high", "xhigh", "max"],
                        help="By default, the one of Claude Code.")
    parser.add_argument("--local-skills", type=Path, default=REPO / "skills",
                        help="Folder with the skills of `skills_new`.")
    parser.add_argument("--max-budget-usd", type=float, default=5.0,
                        help="Equivalent cost at which a session is cut.")
    parser.add_argument("--timeout-minutes", type=float, default=90)
    parser.add_argument("--stop-at-utilization", type=float, default=0.8,
                        help="Usage of the subscription at which the run stops.")
    arguments = parser.parse_args()
    unknown = (set(arguments.conditions) - set(CONDITIONS)) | (
        set(arguments.problems) - set(PROBLEMS)
    )
    if unknown:
        parser.error(f"unknown: {sorted(unknown)}")
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    if arguments.dry_run:
        dry_run(arguments)
    elif arguments.probe:
        probe(arguments)
    elif arguments.run:
        run(arguments)
    else:
        parser.error("give the name of a run, --probe or --dry-run")


if __name__ == "__main__":
    main()
