"""
Report the broken links of a published version of https://skforecast.org.

The pages come from the `sitemap.xml` of the version, which MkDocs generates
with every page of the site, so there is no list to maintain. Each page is
downloaded and the target of each of its links is requested once, however many
pages link to it. The links are sorted into:

- Broken: the server answers that the page does not exist (404, 410) or with
  another client error, the domain does not exist, the `href` is not a valid
  URL, or a page of skforecast.org exists but has no element with the id of
  the anchor (`page.html#id`). The anchors of other sites are not checked.
- Not verified: the server blocks automated requests (401, 403, 429...), fails
  (5xx), redirects without end or does not answer in time, or this machine
  loses the connection. It says nothing about the link: open it in a browser
  if in doubt.

The exit code is 1 if there is any broken link, or if a page of the sitemap
could not be read, since its links are not checked. Otherwise it is 0, also
when some links could not be verified. Only the standard library is needed.

Run it after every `mike deploy`, once Netlify has published the version (see
`tools/docs/site_root/README.md`).

Usage
-----
    python tools/docs/check_published_links.py
    python tools/docs/check_published_links.py 0.28.0

Without a version, it checks `latest`.
"""

from __future__ import annotations

import argparse
import http.client
import re
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import defaultdict
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from html.parser import HTMLParser
from urllib.parse import quote, unquote, urldefrag, urljoin, urlsplit

from canonical_old_versions import LATEST, SITE

# Several sites reject the requests that do not look like those of a browser
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; docs-link-checker)"}
# Some servers never answer a `HEAD`, so the wait before the `GET` is shorter
TIMEOUT = {"HEAD": 8, "GET": 20}
ATTEMPTS = 3
RETRY_DELAY = 3
WORKERS = 32
WORKERS_PER_HOST = 4

# Status codes that do not tell whether the page exists: the server blocks
# automated requests or fails at the moment (999 is the answer of LinkedIn).
# Those of `RETRY_CODES` and every 5xx may work in another attempt.
UNVERIFIED_CODES = {401, 403, 405, 406, 408, 425, 429, 451, 999}
RETRY_CODES = {408, 425, 429}

BROKEN = "broken"
UNVERIFIED = "not verified"


@dataclass
class Result:
    """Answer of a URL: `status` is None if the link works."""

    status: str | None = None
    detail: str = ""
    url: str = ""
    html: str = ""


@dataclass
class Page:
    """Links and ids of an HTML page, and its `href` that are not a URL."""

    url: str
    links: set[str] = field(default_factory=set)
    ids: set[str] = field(default_factory=set)
    invalid: set[str] = field(default_factory=set)


class _PageParser(HTMLParser):
    """Collect the `href` of the links and the ids of a page."""

    def __init__(self) -> None:
        super().__init__()
        self.hrefs: list[str] = []
        self.ids: set[str] = set()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        for name, value in attrs:
            if not value:
                continue
            if name == "id" or (tag == "a" and name == "name"):
                self.ids.add(value)
            elif tag == "a" and name == "href":
                self.hrefs.append(value.strip())


def parse_page(url: str, html: str) -> Page:
    """
    Extract the links and the ids of a page.

    Parameters
    ----------
    url : str
        URL of the page, used to resolve its relative links.
    html : str
        Content of the page.

    Returns
    -------
    Page
        Its links are absolute, only `http` and `https`, and keep the anchor.
        The `href` that cannot be read as a URL are in `invalid`, as written.

    """
    parser = _PageParser()
    parser.feed(html)
    parser.close()
    links, invalid = set(), set()
    for href in parser.hrefs:
        try:
            link = urljoin(url, href)
        except ValueError:
            invalid.add(href)
            continue
        if link.startswith(("http://", "https://")):
            links.add(link)

    return Page(url=url, links=links, ids=parser.ids, invalid=invalid)


def page_key(url: str) -> str:
    """
    Identify a page of skforecast.org regardless of how its URL is written.

    Netlify serves the same page with and without `.html`, and redirects the
    uppercase letters of the path to lowercase.

    Parameters
    ----------
    url : str
        URL of a page, with or without anchor.

    Returns
    -------
    str
        URL without anchor nor query. Those of other sites only lose the anchor.

    """
    url = urldefrag(url).url
    if not is_site(url):
        return url
    path = urlsplit(url).path.lower().removesuffix(".html").removesuffix("/index")

    return SITE + path.rstrip("/")


def is_site(url: str) -> bool:
    """Whether the URL belongs to skforecast.org (not to its subdomains)."""
    return urlsplit(url).netloc.lower() == urlsplit(SITE).netloc


def is_online() -> bool:
    """Whether this machine can connect to skforecast.org at the moment."""
    site = urlsplit(SITE)
    address = (site.hostname, site.port or 443)
    try:
        socket.create_connection(address, timeout=TIMEOUT["HEAD"]).close()
    except OSError:
        return False

    return True


def classify_error(error: Exception) -> tuple[str, str, bool]:
    """
    Decide what the failure of a request says about the link.

    Parameters
    ----------
    error : Exception
        Exception raised by the request.

    Returns
    -------
    tuple
        `BROKEN` or `UNVERIFIED`, the text for the report, and whether another
        attempt may work.

    """
    if isinstance(error, urllib.error.HTTPError):
        retry = error.code in RETRY_CODES or 500 <= error.code < 600
        # `urllib` follows the redirects: a 3xx is one without end, usual in
        # the sites that redirect to themselves until they receive a cookie
        redirect = 300 <= error.code < 400
        unverified = retry or redirect or error.code in UNVERIFIED_CODES
        return UNVERIFIED if unverified else BROKEN, f"HTTP {error.code}", retry

    reason = getattr(error, "reason", error)
    if isinstance(reason, socket.gaierror):
        # Also raised when this machine loses the connection, or when the name
        # servers do not answer (`EAI_AGAIN`), which says nothing about the link
        if not is_online():
            return UNVERIFIED, "this machine has lost the connection", True
        if reason.errno == socket.EAI_AGAIN:
            return UNVERIFIED, "the name of the domain could not be resolved", True
        return BROKEN, "the domain does not exist", True

    return UNVERIFIED, f"{type(reason).__name__}: {reason}", True


class Fetcher:
    """Request URLs from several threads, with few of them on the same host."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._hosts: dict[str, threading.Semaphore] = defaultdict(
            lambda: threading.Semaphore(WORKERS_PER_HOST)
        )

    def _request(self, url: str, method: str) -> Result:
        """Make one request, following redirects. Raise if it fails."""
        # Links may have spaces or accents, which `urllib` does not accept
        url = quote(url, safe="%/:=&?~#+!$,;'@()*[]")
        request = urllib.request.Request(url, method=method, headers=HEADERS)
        with urllib.request.urlopen(request, timeout=TIMEOUT[method]) as response:
            html = ""
            if method == "GET" and response.headers.get_content_type() == "text/html":
                if is_site(response.url):
                    html = response.read().decode("utf-8", errors="replace")
            return Result(url=response.url, html=html)

    def fetch(self, url: str, content: bool = False) -> Result:
        """
        Request a URL, with another attempt if the failure may be temporary.

        Parameters
        ----------
        url : str
            URL without anchor.
        content : bool, default False
            Whether the HTML is needed. If not, the first request is a `HEAD`,
            and a `GET` follows only if it fails, since some servers reject it.

        Returns
        -------
        Result
            Its `html` is empty for the pages of other sites.

        """
        with self._lock:
            host = self._hosts[urlsplit(url).netloc.lower()]
        methods = ["GET"] if content else ["HEAD", "GET"]
        result = Result()
        for attempt in range(1, ATTEMPTS + 1):
            retry = False
            for method in methods:
                try:
                    with host:
                        return self._request(url, method)
                # Any other exception is a bug of this script: it stops the run
                except (OSError, http.client.HTTPException, ValueError) as error:
                    status, detail, retry = classify_error(error)
                    result = Result(status=status, detail=detail)
            if not retry:
                break
            if attempt < ATTEMPTS:
                time.sleep(RETRY_DELAY * attempt)

        return result


def sitemap_pages(version: str) -> list[str]:
    """
    List the pages of a published version.

    Parameters
    ----------
    version : str
        Folder of the version in the site, for example `0.28.0` or `latest`.

    Returns
    -------
    list of str
        URLs in the folder of the version. The sitemap declares the canonical
        ones, which are in `/latest/` since 0.21.0.

    """
    url = f"{SITE}/{version}/sitemap.xml"
    request = urllib.request.Request(url, headers=HEADERS)
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT["GET"]) as response:
            sitemap = response.read().decode("utf-8")
    except urllib.error.URLError as error:
        sys.exit(f"{url} cannot be read ({error}). Is {version} published?")

    paths = re.findall(rf"<loc>\s*{re.escape(SITE)}/[^/<]+/([^<]*?)\s*</loc>", sitemap)
    if not paths:
        sys.exit(f"{url} lists no pages.")

    return [f"{SITE}/{version}/{path}" for path in paths]


def has_anchor(page: Page, fragment: str) -> bool:
    """
    Whether the page has the anchor.

    `#` and `#top` always work, and `#answers=number` is not an anchor: it is
    the state that the forecaster finder reads with JavaScript.
    """
    fragment = fragment.split(":~:")[0]
    return (
        fragment in ("", "top")
        or fragment.startswith("answers=")
        or fragment in page.ids
        or unquote(fragment) in page.ids
    )


def check_links(
    version: str,
) -> tuple[int, int, dict[str, dict[str, tuple[str, set[str]]]], list[str]]:
    """
    Check every link of the pages of a published version.

    Parameters
    ----------
    version : str
        Folder of the version in the site, for example `0.28.0` or `latest`.

    Returns
    -------
    tuple
        Number of pages, number of different links, problems found (for
        `BROKEN` and `UNVERIFIED`, the detail and the source pages of each
        link) and pages of the sitemap that could not be read.

    """
    fetcher = Fetcher()
    problems: dict[str, dict[str, tuple[str, set[str]]]] = {BROKEN: {}, UNVERIFIED: {}}
    pages: dict[str, Page] = {}
    results: dict[str, Result] = {}

    def fetch_all(urls: Iterable[str], content: bool, label: str) -> None:
        """Request the URLs and store the result, and the page if it has HTML."""
        urls = sorted(urls)
        print(f"Requesting {len(urls)} {label}...", flush=True)
        with ThreadPoolExecutor(WORKERS) as executor:
            answers = executor.map(lambda url: fetcher.fetch(url, content), urls)
            for url, result in zip(urls, answers):
                key = page_key(url)
                if result.html:
                    pages[key] = parse_page(result.url, result.html)
                    result.html = ""
                results[key] = result

    sources = sitemap_pages(version)
    fetch_all(sources, True, f"pages of {version}")

    linked_from: dict[str, set[str]] = defaultdict(set)
    invalid: dict[str, set[str]] = defaultdict(set)
    unread = []
    for source in sources:
        key = page_key(source)
        if key in pages:
            for link in pages[key].links:
                linked_from[link].add(source)
            for href in pages[key].invalid:
                invalid[href].add(source)
        else:
            # Without its HTML, the links of the page are not checked
            if results[key].status is None:
                results[key] = Result(status=UNVERIFIED, detail="it has no HTML")
            linked_from[source].add("sitemap.xml")
            unread.append(source)

    # Pages of the site with an anchor are downloaded to look for its id
    anchored, others = {}, {}
    for link in linked_from:
        key = page_key(link)
        if key not in results:
            url, fragment = urldefrag(link)
            group = anchored if fragment and is_site(link) else others
            group.setdefault(key, url)
    others = {key: url for key, url in others.items() if key not in anchored}
    fetch_all(anchored.values(), True, "other pages of the site, linked with an anchor")
    fetch_all(others.values(), False, "other links")

    for link, origins in linked_from.items():
        key = page_key(link)
        status, detail = results[key].status, results[key].detail
        fragment = urldefrag(link).fragment
        if status is None and key in pages and not has_anchor(pages[key], fragment):
            status, detail = BROKEN, f"the page has no #{fragment}"
        if status is not None:
            problems[status][link] = (detail, origins)
    for href, origins in invalid.items():
        problems[BROKEN][href] = ("it is not a valid URL", origins)

    return len(sources), len(linked_from) + len(invalid), problems, unread


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(__doc__ or "").strip().split("\n\n")[0]
    )
    parser.add_argument(
        "version",
        nargs="?",
        default=LATEST,
        help="Published version to check, for example 0.28.0 (default: %(default)s).",
    )
    args = parser.parse_args()

    n_pages, n_links, problems, unread = check_links(args.version)

    for status in (UNVERIFIED, BROKEN):
        links = problems[status]
        if links:
            print(f"\n{status.capitalize()} ({len(links)})")
            print("=" * 80)
        for link, (detail, origins) in sorted(links.items()):
            print(f"{link}\n    {detail}")
            for origin in sorted(origins):
                print(f"    in {origin}")

    print(
        f"\n{n_pages} pages and {n_links} different links checked: "
        f"{len(problems[BROKEN])} broken, {len(problems[UNVERIFIED])} not verified."
    )
    if unread:
        print(
            f"Pages of the sitemap that could not be read: {len(unread)} (`in "
            "sitemap.xml` above). Their links were not checked: run it again."
        )
    sys.exit(1 if problems[BROKEN] or unread else 0)


if __name__ == "__main__":
    main()
