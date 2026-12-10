"""
Semantics of the proposed common check of the minimum backend version (plan
02, section 3.4), compared with the three inline checks of the adapters (T0,
ChakraTS, ci-proto), which compare the first digit groups of the version string.

No backend is needed:

    python dev/foundation_adapters_review/evidence/cross_cutting/version_check_semantics.py
"""

import re
from importlib.metadata import version

from packaging.requirements import InvalidRequirement, Requirement
from packaging.version import InvalidVersion, Version

print(f"packaging {version('packaging')}")


def proposed(backend_package: str, installed: str | None) -> str:
    """Outcome of the proposed helper: 'skip', 'ok' or 'ImportError'."""
    try:
        requirement = Requirement(backend_package)
    except InvalidRequirement:
        return "skip (not a requirement)"
    if not requirement.specifier or installed is None:
        return "skip"
    try:
        release = Version(installed).base_version
    except InvalidVersion:
        return "skip (invalid version)"
    ok = requirement.specifier.contains(release, prereleases=True)
    return "ok" if ok else f"ImportError: requires {requirement.name}{requirement.specifier}"


def inline(installed: str | None, minimum: tuple) -> str:
    """Outcome of the inline checks of T0, ChakraTS and ci-proto."""
    release = tuple(int(part) for part in re.findall(r"\d+", installed or "")[: len(minimum)])
    return "ImportError" if release and release < minimum else ("ok" if release else "skip")


cases = [
    ("tfc-t0[torch]>=0.6", (0, 6), ["0.5.0", "0.6.0", "0.6.0rc1", "0.6.1", "0.10.0rc1", "0.6.0+cpu", None]),
    ("yhatmodels>=0.1.3", (0, 1, 3), ["0.1.2", "0.1.3", "0.1.3rc1", "0.1rc3", "0.2", None]),
    ("continuousintelligence>=0.3.0", (0, 3, 0), ["0.2.0", "0.3", "0.3.0", "0.3.0rc1", "0.3rc1", None]),
    ("tsicl>=0.3.0", (0, 3), ["0.2.1", "0.3.0", "0.3.0rc1", "0.3.1.dev2"]),
    ("fakepkg>=0.6,<0.7", (0, 6), ["0.6.5", "0.7.0", "0.7.0rc1"]),
    ("chronos-forecasting", (), ["2.3.2"]),
    ("timestral @ git+https://github.com/mistralai/timestral.git", (), ["1.0.0"]),
    ("tfc-t0[torch]>=0.6", (0, 6), ["not-a-version"]),
]
for backend_package, minimum, versions in cases:
    print(f"\n{backend_package}")
    for installed in versions:
        line = f"  installed={installed!s:<14} proposed: {proposed(backend_package, installed)}"
        if minimum:
            line += f" | inline: {inline(installed, minimum)}"
        print(line)

requirement = Requirement("tfc-t0[torch]>=0.6")
print(f"\nname={requirement.name!r} extras={sorted(requirement.extras)} specifier={str(requirement.specifier)!r}")
print(f"name of a URL requirement: {Requirement('timestral @ git+https://github.com/mistralai/timestral.git').name!r}")
