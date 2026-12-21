"""
Tests of check_published_links.py (broken links of the published
documentation). They need no network: the site is a local server. Run them with
`python -m pytest tools/docs/test_check_published_links.py -q -p no:cacheprovider`.
"""

import http.client
import socket
import sys
import threading
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

TOOL_DIR = Path(__file__).parent

sys.path.insert(0, str(TOOL_DIR))
try:
    import check_published_links as links
finally:
    sys.path.remove(str(TOOL_DIR))

BROKEN, UNVERIFIED = links.BROKEN, links.UNVERIFIED


class _Site(ThreadingHTTPServer):
    """
    Local server that plays skforecast.org as `localhost` and another site as
    `127.0.0.1` (`external`). `routes` holds what each path answers (see
    `_Handler`) and `requests` the method and path of the requests received.
    """

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.routes = {}
        self.requests = []
        self.url = f"http://localhost:{self.server_port}"
        self.external = f"http://127.0.0.1:{self.server_port}"


class _Handler(BaseHTTPRequestHandler):
    """
    Answer with the route of the path: a string is the HTML of a page, an int
    a status code, a tuple a status code and the `Location` of a redirect, and
    a function receives the method and returns one of them. Unknown paths
    answer 404.
    """

    server: _Site

    def log_message(self, format, *args):
        pass

    def _answer(self):
        self.server.requests.append((self.command, self.path))
        route = self.server.routes.get(self.path, 404)
        if callable(route):
            route = route(self.command)
        status, body, location = 200, b"", None
        if isinstance(route, str):
            body = route.encode()
        elif isinstance(route, int):
            status = route
        else:
            status, location = route
        self.send_response(status)
        if location:
            self.send_header("Location", location)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    do_GET = _answer
    do_HEAD = _answer


@pytest.fixture
def site(monkeypatch):
    """Local server that the script takes for skforecast.org, without waits."""
    server = _Site()
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    monkeypatch.setattr(links, "SITE", server.url)
    monkeypatch.setattr(links, "RETRY_DELAY", 0)
    yield server
    server.shutdown()
    server.server_close()


def publish(site, pages):
    """
    Publish the pages (name and HTML) as the version `v1`. As in the real
    site, its sitemap declares them in `/latest/`.
    """
    for name, html in pages.items():
        site.routes[f"/v1/{name}"] = html
    site.routes["/v1/sitemap.xml"] = "".join(
        f"<url><loc>{links.SITE}/latest/{name}</loc></url>" for name in pages
    )


def link(url):
    return f'<a href="{url}">link</a>'


def run_main(monkeypatch):
    """Exit code of the script for the version `v1`."""
    monkeypatch.setattr(sys, "argv", ["check_published_links.py", "v1"])
    with pytest.raises(SystemExit) as exit_info:
        links.main()

    return exit_info.value.code


@pytest.mark.parametrize(
    "url",
    [
        "https://skforecast.org/latest/api/forecasterrecursive.html",
        "https://skforecast.org/latest/api/forecasterrecursive",
        "https://skforecast.org/latest/api/ForecasterRecursive.html",
        "https://skforecast.org/latest/api/forecasterrecursive/",
        "https://skforecast.org/latest/api/forecasterrecursive.html#fit",
        "https://skforecast.org/latest/api/forecasterrecursive.html?q=1",
        "http://skforecast.org/latest/api/forecasterrecursive.html",
    ],
)
def test_page_key_same_page_however_it_is_written(url):
    expected = "https://skforecast.org/latest/api/forecasterrecursive"
    assert links.page_key(url) == expected


@pytest.mark.parametrize(
    "url, expected",
    [
        ("https://skforecast.org/latest/index.html", "https://skforecast.org/latest"),
        ("https://skforecast.org/latest/", "https://skforecast.org/latest"),
        # Other sites, subdomains included, only lose the anchor.
        ("https://github.com/Org/Repo/#readme", "https://github.com/Org/Repo/"),
        ("https://ai.skforecast.org/A.html#x", "https://ai.skforecast.org/A.html"),
    ],
)
def test_page_key(url, expected):
    assert links.page_key(url) == expected


@pytest.mark.parametrize(
    "fragment, expected",
    [
        ("", True),
        ("top", True),
        ("exists", True),
        ("%C3%A1rbol", True),
        ("exists:~:text=some%20text", True),
        # State of the forecaster finder, read with JavaScript.
        ("answers=number", True),
        ("missing", False),
        ("Exists", False),
        ("typo=1", False),
    ],
)
def test_has_anchor(fragment, expected):
    page = links.Page(
        url="https://skforecast.org/latest/a.html", ids={"exists", "árbol"}
    )
    assert links.has_anchor(page, fragment) is expected


def test_parse_page():
    html = """
        <h1 id="title">Title</h1> <a name="old-anchor"></a>
        <a href="b.html#section">relative</a>
        <a href="../0.12.0/c.html">other version</a>
        <a href="#title">same page</a>
        <a href=" https://github.com/skforecast/skforecast ">absolute</a>
        <a href="mailto:someone@example.com">not http</a>
        <a href="http://[not-a-url/x">invalid</a>
        <img src="not-a-link.png">
    """
    page = links.parse_page("https://skforecast.org/latest/guide/a.html", html)

    assert page.links == {
        "https://skforecast.org/latest/guide/b.html#section",
        "https://skforecast.org/latest/0.12.0/c.html",
        "https://skforecast.org/latest/guide/a.html#title",
        "https://github.com/skforecast/skforecast",
    }
    assert page.ids == {"title", "old-anchor"}
    assert page.invalid == {"http://[not-a-url/x"}


def http_error(code):
    headers = http.client.HTTPMessage()
    return urllib.error.HTTPError("https://example.com", code, "", headers, None)


@pytest.mark.parametrize(
    "error, expected",
    [
        (http_error(404), (BROKEN, "HTTP 404", False)),
        (http_error(410), (BROKEN, "HTTP 410", False)),
        (http_error(400), (BROKEN, "HTTP 400", False)),
        (http_error(403), (UNVERIFIED, "HTTP 403", False)),
        (http_error(999), (UNVERIFIED, "HTTP 999", False)),
        (http_error(429), (UNVERIFIED, "HTTP 429", True)),
        (http_error(503), (UNVERIFIED, "HTTP 503", True)),
        # Redirection without end: `urllib` follows the others.
        (http_error(302), (UNVERIFIED, "HTTP 302", False)),
        (
            urllib.error.URLError(socket.gaierror(socket.EAI_NONAME, "not known")),
            (BROKEN, "the domain does not exist", True),
        ),
        (
            urllib.error.URLError(socket.gaierror(socket.EAI_AGAIN, "try again")),
            (UNVERIFIED, "the name of the domain could not be resolved", True),
        ),
        (TimeoutError("timed out"), (UNVERIFIED, "TimeoutError: timed out", True)),
        (
            http.client.RemoteDisconnected("closed"),
            (UNVERIFIED, "RemoteDisconnected: closed", True),
        ),
    ],
)
def test_classify_error(monkeypatch, error, expected):
    monkeypatch.setattr(links, "is_online", lambda: True)
    assert links.classify_error(error) == expected


def test_classify_error_unknown_domain_without_connection(monkeypatch):
    """
    Without connection every domain looks like one that does not exist, so
    the link is not given as broken.
    """
    monkeypatch.setattr(links, "is_online", lambda: False)
    error = urllib.error.URLError(socket.gaierror(socket.EAI_NONAME, "not known"))

    status, detail, retry = links.classify_error(error)

    assert (status, retry) == (UNVERIFIED, True)
    assert detail == "this machine has lost the connection"


def test_is_online(site, monkeypatch):
    assert links.is_online()

    with socket.socket() as closed:
        closed.bind(("127.0.0.1", 0))
        port = closed.getsockname()[1]
    monkeypatch.setattr(links, "SITE", f"http://127.0.0.1:{port}")
    assert not links.is_online()


def test_fetch_get_when_head_is_rejected(site):
    site.routes["/page"] = lambda method: 405 if method == "HEAD" else "<p>ok</p>"

    result = links.Fetcher().fetch(f"{site.external}/page")

    assert result.status is None
    assert site.requests == [("HEAD", "/page"), ("GET", "/page")]


def test_fetch_another_attempt_when_the_server_fails(site):
    answers = iter([503, 503, "<p>ok</p>"])
    site.routes["/page"] = lambda method: next(answers)

    result = links.Fetcher().fetch(f"{site.external}/page")

    assert result.status is None
    assert site.requests == [("HEAD", "/page"), ("GET", "/page"), ("HEAD", "/page")]


def test_fetch_does_not_hide_a_bug_of_the_script(monkeypatch):
    """
    Only the failures of a request make a link not verified. Any other
    exception must stop the run, instead of ending with exit code 0.
    """

    def request_with_a_bug(self, url, method):
        raise TypeError("a bug")

    monkeypatch.setattr(links.Fetcher, "_request", request_with_a_bug)
    with pytest.raises(TypeError, match="a bug"):
        links.Fetcher().fetch("https://example.com")


def test_sitemap_pages_exit_when_version_is_not_published(site):
    with pytest.raises(SystemExit, match="Is v2 published?"):
        links.sitemap_pages("v2")


def test_check_links(site):
    """
    Whole run on a version of two pages, with every kind of link.
    """
    ext = site.external
    good = [
        "a.html#exists",
        "a#exists",
        "a.html#answers=number",
        "moved.html#exists",
        "../v1/index.html#top",
        f"{ext}/ok",
        f"{ext}/ok#not-checked-in-other-sites",
        f"{ext}/head-405",
        f"{ext}/with space/é",
        f"{ext}/redirect",
    ]
    broken = {
        "a.html#missing": "the page has no #missing",
        "a.html#typo=1": "the page has no #typo=1",
        "moved.html#missing": "the page has no #missing",
        "gone.html": "HTTP 404",
        f"{ext}/gone": "HTTP 404",
        f"{ext}/bad-request": "HTTP 400",
        "http://[not-a-url/x": "it is not a valid URL",
    }
    unverified = {
        f"{ext}/forbidden": "HTTP 403",
        f"{ext}/too-many": "HTTP 429",
        f"{ext}/loop": "HTTP 302",
    }
    publish(
        site,
        {
            "index.html": "".join(map(link, [*good, *broken, *unverified])),
            "a.html": '<h2 id="exists">Section</h2>' + link(f"{ext}/ok"),
        },
    )
    site.routes |= {
        "/v1/moved.html": (301, "/v1/a.html"),
        "/ok": "<p>ok</p>",
        "/head-405": lambda method: 405 if method == "HEAD" else "<p>ok</p>",
        "/with%20space/%C3%A9": "<p>ok</p>",
        "/redirect": (302, "/ok"),
        "/bad-request": 400,
        "/forbidden": 403,
        "/too-many": 429,
        "/loop": (302, "/loop"),
    }

    n_pages, n_links, problems, unread = links.check_links("v1")

    index = f"{links.SITE}/v1/index.html"
    assert n_pages == 2
    assert n_links == len(good) + len(broken) + len(unverified)
    assert unread == []
    assert problems[BROKEN] == {
        url if "://" in url else f"{links.SITE}/v1/{url}": (detail, {index})
        for url, detail in broken.items()
    }
    assert problems[UNVERIFIED] == {
        url: (detail, {index}) for url, detail in unverified.items()
    }
    # Each target is requested once, however many links and pages point to it.
    assert site.requests.count(("HEAD", "/ok")) == 2  # `/ok` and `/redirect`
    assert site.requests.count(("GET", "/v1/a.html")) == 2  # `a` and `moved`


def test_check_links_page_of_sitemap_not_read(site):
    publish(site, {"index.html": link("other.html"), "other.html": "<p>x</p>"})
    site.routes["/v1/other.html"] = 503

    n_pages, n_links, problems, unread = links.check_links("v1")

    other = f"{links.SITE}/v1/other.html"
    assert unread == [other]
    assert problems[BROKEN] == {}
    assert problems[UNVERIFIED] == {
        other: ("HTTP 503", {f"{links.SITE}/v1/index.html", "sitemap.xml"})
    }


def test_check_links_page_of_sitemap_without_html(site):
    publish(site, {"index.html": ""})

    n_pages, n_links, problems, unread = links.check_links("v1")

    index = f"{links.SITE}/v1/index.html"
    assert unread == [index]
    assert problems[UNVERIFIED] == {index: ("it has no HTML", {"sitemap.xml"})}


@pytest.mark.parametrize(
    "target, expected",
    [
        ("/ok", 0),
        ("/gone", 1),
        # A link that is not verified does not change the exit code.
        ("/forbidden", 0),
    ],
)
def test_main_exit_code(site, monkeypatch, target, expected):
    publish(site, {"index.html": link(site.external + target)})
    site.routes |= {"/ok": "<p>ok</p>", "/forbidden": 403}

    assert run_main(monkeypatch) == expected


def test_main_exit_code_1_when_page_of_sitemap_not_read(site, monkeypatch, capsys):
    """
    The links of a page that cannot be read are not checked, so the run must
    not end with exit code 0, even with no broken link.
    """
    publish(site, {"index.html": "<p>no links</p>", "other.html": "<p>x</p>"})
    site.routes["/v1/other.html"] = 503

    assert run_main(monkeypatch) == 1

    output = capsys.readouterr().out
    assert "0 broken, 1 not verified" in output
    assert "Pages of the sitemap that could not be read: 1" in output
