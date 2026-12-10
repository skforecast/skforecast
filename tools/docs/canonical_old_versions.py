"""
Point the canonical URL of the old versions of skforecast.org to `/latest/`.

`mike` publishes each version of the docs in a folder of the `gh-pages` branch,
which Netlify serves at https://skforecast.org. Since 0.21.0 the build declares
the canonical URL of every page in `/latest/` (`canonical_version: latest` in
`mkdocs.yml`), but older versions declare their own URL, or one on
`joaquinamatrodrigo.github.io`, a domain that no longer exists. This script
rewrites, in a local clone of `gh-pages`, only the `href` of the
`<link rel="canonical" href="...">` tag of each HTML page of the given
versions. The file is read and written as bytes and nothing else changes.

The new canonical URL of a page is `https://skforecast.org/latest/<path>`, with
the path in lowercase (Netlify answers uppercase URLs with a 301 redirect) and
translated with `RENAMED` for pages that moved, when the page:

- exists in `latest/` of the clone and declares that same canonical URL, and
- has a source in `docs/` of this repository, so it will still exist when the
  next version replaces `latest/`.

A page without an equivalent keeps a canonical URL to itself, in lowercase,
instead of pointing to another page. Any other value of the current `href`
(not the page's own URL, nor its `/latest/` URL in any letter case, nor the
target) is reported as unexpected, and then nothing is written.

The script is idempotent. Run it again (dry run first) after deploying a new
version, whose docs may remove or rename pages, and after redeploying an old
version with `mike`, which replaces its whole folder. See
`tools/docs/site_root/README.md`.

Usage
-----
    python tools/docs/canonical_old_versions.py <clone> --versions 0.12.0 0.12.1
    python tools/docs/canonical_old_versions.py <clone> --apply
    python tools/docs/canonical_old_versions.py <clone> --verify-diff
    python tools/docs/canonical_old_versions.py <clone> --check-targets
    python tools/docs/canonical_old_versions.py <clone> --check-published 3

Without `--versions`, every version of `versions.json` is processed. The
`latest/` folder and the folders of the versions must be checked out (a sparse
checkout of their HTML files is enough).
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SITE = "https://skforecast.org"
OLD_SITE = "https://joaquinamatrodrigo.github.io/skforecast"
LATEST = "latest"
USER_AGENT = "skforecast-docs-check"

# Pages of old versions whose equivalent in `latest` has another path
# (lowercase paths relative to the version folder)
RENAMED = {
    "user_guides/autoregresive-forecaster.html": "user_guides/autoregressive-forecaster.html",
    "user_guides/probabilistic-forecasting.html": "user_guides/probabilistic-forecasting-overview.html",
    "api/forecasterautoreg.html": "api/forecasterrecursive.html",
    "examples/examples.html": "examples/examples_english.html",
    "user_guides/user-guides.html": "user_guides/table-of-contents.html",
    "introduction-forecasting/forecaster-parameters.html": "quick-start/forecaster-parameters.html",
    "api/sarimax.html": "api/stats.html",
    "api/model_selection_multiseries.html": "api/model_selection.html",
    "faq/time-series-differentiation.html": "user_guides/time-series-differentiation.html",
    "introduction-forecasting/forecaster-attributes.html": "quick-start/forecaster-attributes.html",
    "user_guides/quick-start-skforecast.html": "quick-start/quick-start-skforecast.html",
    "faq/stacking-ensemble-models-forecasting.html": "user_guides/stacking-ensemble-models-forecasting.html",
    "faq/faq.html": "faq/table-of-contents.html",
    "api/forecasterautoregdirect.html": "api/forecasterdirect.html",
    "api/forecastermultiseries.html": "api/forecasterrecursivemultiseries.html",
    "api/forecastermultivariate.html": "api/forecasterdirectmultivariate.html",
    "api/forecasterbaseline.html": "api/forecasterequivalentdate.html",
    "api/forecastersarimax.html": "api/forecasterstats.html",
    "api/model_selection_sarimax.html": "api/model_selection.html",
    "authors/authors.html": "more/about-skforecast.html",
    "user_guides/plot-forecaster-residuals.html": "user_guides/plotting.html",
}

CANONICAL_RE = re.compile(rb'<link rel="canonical" href="([^"]*)">')
BLANK_TAG = b'<link rel="canonical" href="">'

STATUSES = [
    "to-latest",
    "to-latest-renamed",
    "to-own",
    "unchanged",
    "no-equivalent",
    "no-tag",
    "unexpected",
]


@dataclass
class Page:
    """Canonical URL of one HTML file of a version, and what to do with it."""

    version: str
    path: str
    current: str
    new: str
    status: str
    start: int = -1
    end: int = -1


def _docs_sources(docs: Path) -> set[str]:
    """
    Lowercase paths of the HTML pages that have a source in `docs/`.

    Parameters
    ----------
    docs : Path
        The `docs/` folder of the repository.

    Returns
    -------
    set of str
        Paths relative to the site root, such as `api/forecasterrecursive.html`.

    """
    sources = set()
    for path in docs.rglob("*"):
        if path.suffix in (".md", ".ipynb") and "overrides" not in path.parts:
            relative = path.relative_to(docs).with_suffix(".html").as_posix().lower()
            sources.add("index.html" if relative == "readme.html" else relative)

    return sources


def _latest_canonicals(clone: Path) -> dict[str, str]:
    """
    Canonical URL of each page of `latest/`, keyed by its lowercase path.

    Parameters
    ----------
    clone : Path
        Root of the `gh-pages` clone.

    Returns
    -------
    dict
        Lowercase path relative to `latest/` and its canonical URL.

    """
    folder = clone / LATEST
    if not folder.is_dir():
        sys.exit(f"{folder} does not exist: check out the HTML files of {LATEST}/.")
    canonicals = {}
    for path in folder.rglob("*.html"):
        matches = CANONICAL_RE.findall(path.read_bytes())
        if len(matches) == 1:
            relative = path.relative_to(folder).as_posix().lower()
            canonicals[relative] = matches[0].decode()

    return canonicals


def _classify(
    version: str,
    path: str,
    data: bytes,
    latest: dict[str, str],
    sources: set[str],
) -> Page:
    """
    Decide the new canonical URL of one HTML file.

    Parameters
    ----------
    version : str
        Version folder, such as `0.12.0`.
    path : str
        Path of the file relative to the version folder, with its letter case.
    data : bytes
        Content of the file.
    latest : dict
        Output of `_latest_canonicals`.
    sources : set
        Output of `_docs_sources`.

    Returns
    -------
    Page
        The current and new canonical URL, the status and the position of the
        `href` value in `data`.

    """
    matches = list(CANONICAL_RE.finditer(data))
    if not matches:
        return Page(version, path, "", "", "no-tag")
    if len(matches) > 1:
        return Page(version, path, "", "", "unexpected")

    match = matches[0]
    current = match.group(1).decode()
    lower = path.lower()
    own_urls = {f"{SITE}/{version}/{path}", f"{OLD_SITE}/{version}/{path}"}
    own_lower = f"{SITE}/{version}/{lower}"
    latest_own = f"{SITE}/{LATEST}/{lower}"

    target = RENAMED.get(lower, lower)
    target_url = f"{SITE}/{LATEST}/{target}"
    has_equivalent = latest.get(target) == target_url and target in sources

    allowed = own_urls | {own_lower, target_url}
    if current not in allowed and current.lower() != latest_own:
        return Page(version, path, current, "", "unexpected")

    if has_equivalent:
        new = target_url
        status = "to-latest-renamed" if target != lower else "to-latest"
    else:
        new = own_lower
        status = "to-own"
    if new == current:
        status = "unchanged" if has_equivalent else "no-equivalent"

    return Page(version, path, current, new, status, match.start(1), match.end(1))


def _git(clone: Path, *args: str, data: bytes | None = None) -> bytes:
    """Run a git command in the clone and return its standard output."""
    result = subprocess.run(
        ["git", "-C", str(clone), *args], input=data, capture_output=True
    )
    if result.returncode != 0:
        sys.exit(f"git {' '.join(args)} failed:\n{result.stderr.decode()}")

    return result.stdout


def _default_versions(clone: Path) -> list[str]:
    """Versions listed in `versions.json` of the clone's HEAD."""
    versions = json.loads(_git(clone, "show", "HEAD:versions.json"))

    return [entry["version"] for entry in versions]


def scan(clone: Path, versions: list[str], docs: Path) -> list[Page]:
    """
    Classify every HTML file of the given versions.

    Parameters
    ----------
    clone : Path
        Root of the `gh-pages` clone.
    versions : list of str
        Version folders to process.
    docs : Path
        The `docs/` folder of the repository.

    Returns
    -------
    list of Page
        One entry per HTML file, sorted by version and path.

    """
    latest = _latest_canonicals(clone)
    sources = _docs_sources(docs)
    pages = []
    for version in versions:
        folder = clone / version
        if not folder.is_dir():
            sys.exit(
                f"{folder} does not exist: add it to the sparse checkout or "
                "remove it from --versions."
            )
        for file in sorted(folder.rglob("*.html")):
            path = file.relative_to(folder).as_posix()
            pages.append(_classify(version, path, file.read_bytes(), latest, sources))

    return pages


def apply(clone: Path, pages: list[Page]) -> int:
    """
    Write the new `href` of the pages whose canonical URL changes.

    Parameters
    ----------
    clone : Path
        Root of the `gh-pages` clone.
    pages : list of Page
        Output of `scan`, without unexpected pages.

    Returns
    -------
    int
        Number of files written.

    """
    written = 0
    for page in pages:
        if page.status not in ("to-latest", "to-latest-renamed", "to-own"):
            continue
        file = clone / page.version / page.path
        data = file.read_bytes()
        if data[page.start : page.end].decode() != page.current:
            sys.exit(f"{file} changed while running the script.")
        file.write_bytes(data[: page.start] + page.new.encode() + data[page.end :])
        written += 1

    return written


def _print_summary(pages: list[Page]) -> None:
    """Print the number of pages of each status per version."""
    counts: dict[str, Counter] = {}
    for page in pages:
        counts.setdefault(page.version, Counter())[page.status] += 1
    print("version\t" + "\t".join(STATUSES))
    total: Counter = Counter()
    for version, counter in counts.items():
        total.update(counter)
        print(version + "\t" + "\t".join(str(counter[s]) for s in STATUSES))
    print("total\t" + "\t".join(str(total[s]) for s in STATUSES))
    changed = sum(total[s] for s in ("to-latest", "to-latest-renamed", "to-own"))
    print(f"\nFiles to change: {changed}")


def _write_report(pages: list[Page], report: Path) -> None:
    """Write one row per HTML file to a TSV file."""
    with open(report, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["version", "path", "status", "current", "new"])
        for page in pages:
            writer.writerow(
                [page.version, page.path, page.status, page.current, page.new]
            )


def verify_diff(clone: Path, versions: list[str], base: str) -> bool:
    """
    Check that the clone differs from `base` only in the canonical `href`.

    Every changed file must be a modified HTML file of one of `versions`, with
    exactly one canonical tag in both versions of the file, and identical to
    `base` once the two `href` values are blanked.

    Parameters
    ----------
    clone : Path
        Root of the `gh-pages` clone.
    versions : list of str
        Version folders that may change.
    base : str
        Commit to compare the working tree with, such as `HEAD` or `HEAD~1`.

    Returns
    -------
    bool
        True if every check passes.

    """
    ok = True
    status = _git(clone, "status", "--porcelain", "--untracked-files=all").decode()
    for line in status.splitlines():
        if line[:2] not in (" M", "M ", "MM"):
            print(f"Unexpected entry in git status: {line}")
            ok = False

    numstat = _git(clone, "diff", "--no-renames", "--numstat", "-z", base).split(b"\0")
    paths = []
    for entry in filter(None, numstat):
        added, removed, path = entry.decode().split("\t", 2)
        paths.append(path)
        version = path.split("/", 1)[0]
        if version not in versions or not path.endswith(".html"):
            print(f"Outside the requested versions: {path}")
            ok = False
        if (added, removed) != ("1", "1"):
            print(
                f"{path}: {added} lines added and {removed} removed, expected 1 and 1"
            )
            ok = False

    if paths:
        request = "".join(f"{base}:{path}\n" for path in paths).encode()
        output = _git(clone, "cat-file", "--batch", data=request)
        position = 0
        for path in paths:
            header_end = output.index(b"\n", position)
            header = output[position:header_end].split()
            if header[-1] == b"missing":
                position = header_end + 1
                print(f"{path}: not in {base}")
                ok = False
                continue
            size = int(header[2])
            old = output[header_end + 1 : header_end + 1 + size]
            position = header_end + 1 + size + 1
            new_file = clone / path
            if not new_file.is_file():
                print(f"{path}: deleted")
                ok = False
                continue
            new = new_file.read_bytes()
            old_matches = CANONICAL_RE.findall(old)
            new_matches = CANONICAL_RE.findall(new)
            if len(old_matches) != 1 or len(new_matches) != 1:
                print(f"{path}: not exactly one canonical tag")
                ok = False
            elif CANONICAL_RE.sub(BLANK_TAG, old) != CANONICAL_RE.sub(BLANK_TAG, new):
                print(f"{path}: changes outside the canonical href")
                ok = False

    print(f"Changed files compared with {base}: {len(paths)}")
    print("verify-diff: OK" if ok else "verify-diff: FAILED")

    return ok


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)


def _request(url: str, method: str) -> tuple[int, bytes]:
    """Return the status code and body of `url`, without following redirects."""
    request = urllib.request.Request(
        url, method=method, headers={"User-Agent": USER_AGENT}
    )
    try:
        with _OPENER.open(request, timeout=30) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, b""


def check_targets(pages: list[Page], pause: float) -> bool:
    """
    Check that every new canonical URL answers 200 without a redirect.

    Parameters
    ----------
    pages : list of Page
        Output of `scan`.
    pause : float
        Seconds between requests.

    Returns
    -------
    bool
        True if every URL answers 200.

    """
    urls = sorted({page.new for page in pages if page.new})
    failed = []
    for url in urls:
        code, _ = _request(url, "HEAD")
        if code != 200:
            failed.append((url, code))
            print(f"{code}\t{url}")
        time.sleep(pause)
    print(f"Target URLs checked: {len(urls)}, not 200: {len(failed)}")

    return not failed


def check_published(pages: list[Page], n: int, pause: float) -> bool:
    """
    Check the canonical URL served by skforecast.org for a sample of pages.

    For each version, `n` pages are taken at regular intervals among those
    with a canonical tag. The page is requested with its lowercase path, the
    one Netlify serves without a redirect.

    Parameters
    ----------
    pages : list of Page
        Output of `scan`, after `--apply` was pushed and deployed.
    n : int
        Pages per version.
    pause : float
        Seconds between requests.

    Returns
    -------
    bool
        True if every sampled page serves the expected canonical URL.

    """
    by_version: dict[str, list[Page]] = {}
    for page in pages:
        if page.new:
            by_version.setdefault(page.version, []).append(page)
    ok = True
    for version, candidates in by_version.items():
        step = max(len(candidates) // n, 1)
        for page in candidates[::step][:n]:
            url = f"{SITE}/{version}/{page.path.lower()}"
            code, body = _request(url, "GET")
            served = CANONICAL_RE.findall(body)
            served_url = served[0].decode() if len(served) == 1 else None
            result = "OK" if code == 200 and served_url == page.new else "MISMATCH"
            ok &= result == "OK"
            print(f"{result}\t{code}\t{url}\t{served_url}")
            time.sleep(pause)

    return ok


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(__doc__ or "").strip().split("\n\n")[0]
    )
    parser.add_argument("clone", type=Path, help="Root of a local clone of gh-pages.")
    parser.add_argument(
        "--versions", nargs="+", help="Version folders (default: all of versions.json)."
    )
    parser.add_argument(
        "--docs",
        type=Path,
        default=ROOT / "docs",
        help="docs/ folder of the repository.",
    )
    parser.add_argument("--apply", action="store_true", help="Write the changes.")
    parser.add_argument(
        "--report", type=Path, help="Write one row per file to a TSV file."
    )
    parser.add_argument(
        "--verify-diff", action="store_true", help="Check the diff of the clone."
    )
    parser.add_argument(
        "--base", default="HEAD", help="Commit that --verify-diff compares with."
    )
    parser.add_argument(
        "--check-targets", action="store_true", help="HEAD request to each new URL."
    )
    parser.add_argument(
        "--check-published",
        type=int,
        metavar="N",
        help="Check N live pages per version.",
    )
    parser.add_argument(
        "--pause", type=float, default=1.0, help="Seconds between requests."
    )
    args = parser.parse_args()

    clone = args.clone.resolve()
    versions = args.versions or _default_versions(clone)
    if LATEST in versions:
        sys.exit(f"{LATEST}/ is the reference, it cannot be processed.")

    if args.verify_diff:
        sys.exit(0 if verify_diff(clone, versions, args.base) else 1)

    pages = scan(clone, versions, args.docs.resolve())
    _print_summary(pages)
    if args.report:
        _write_report(pages, args.report)

    unexpected = [page for page in pages if page.status == "unexpected"]
    for page in unexpected:
        print(f"Unexpected canonical tag: {page.version}/{page.path} {page.current!r}")
    if unexpected:
        sys.exit(1)

    ok = True
    if args.check_targets:
        ok &= check_targets(pages, args.pause)
    if args.check_published:
        ok &= check_published(pages, args.check_published, args.pause)
    if not ok:
        print("Checks failed: nothing written.")
        sys.exit(1)
    if args.apply:
        print(f"Files written: {apply(clone, pages)}")
    else:
        print("Dry run: nothing written (use --apply).")


if __name__ == "__main__":
    main()
