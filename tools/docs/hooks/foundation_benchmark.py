"""
MkDocs hook that renders the benchmark of the foundation models.

The page `docs/user_guides/foundation-models-benchmark.md` contains a single
`<!-- FOUNDATION-BENCHMARK -->` marker. This hook replaces it with the charts
and tables of the benchmark and the sentences that carry a number, so that
none of them is written by hand (their styles and script are
`docs/stylesheets/foundation-benchmark.css` and
`docs/javascripts/foundation-benchmark.js`):

- The results are the `summary_*.csv` files of
  `benchmarks/foundation_models/results/`, written by `summarize.py` of that
  folder (its `README.md` explains how to repeat the benchmark).
- The name of each model, its license and its section in the page "Supported
  foundation models" come from the sources of that page
  (`foundation_catalog.py`).

Registered in `mkdocs.yml` as:

    hooks:
      - tools/docs/hooks/foundation_benchmark.py

Run this file to check that the page can be rendered without building the
site (CI does it on the pull requests that touch its sources). It also fails
when a registered adapter has no result, so that a new adapter is measured or
the page is told why it is not (`NOT_MEASURED`):

    python tools/docs/hooks/foundation_benchmark.py           # check
    python tools/docs/hooks/foundation_benchmark.py --print   # print the Markdown
"""

import html
import math
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RESULTS = ROOT / "benchmarks" / "foundation_models" / "results"
PAGE = "user_guides/foundation-models-benchmark.md"
MARKER = "<!-- FOUNDATION-BENCHMARK -->"
CATALOG = "foundation-models-catalog.md"
SYNTHETIC = "autogluon/chronos-2-synth"
# Adapters without results, and why. Shown on the page.
NOT_MEASURED = {"Chronos3Adapter": "Added after the run of the benchmark: not measured yet."}
# Machine of the published run, shown under the chart of the times. Update it
# when the benchmark is run on another one.
MACHINE = "Apple M5 laptop, 10 cores, 16 GB of memory, no NVIDIA GPU"
# What the license of a model asks for in a published benchmark, by model_id:
# the name to give it and the citation of its model card (ChakraTS: section 5.2
# of its license).
NAMES = {"yhatlabs/ChakraTS-OS-10M": "ChakraTS-OS-10M"}
CITATIONS = {
    "yhatlabs/ChakraTS-OS-10M": (
        "@misc{yhatlabs2026chakratsos,\n"
        "  title        = {{ChakraTS-OS}: open-weight time-series forecasting "
        "models},\n"
        "  author       = {{YHat Labs}},\n"
        "  year         = {2026},\n"
        "  howpublished = {\\url{https://huggingface.co/yhatlabs/ChakraTS-OS-10M}},"
        "\n"
        "  url          = {https://huggingface.co/yhatlabs/ChakraTS-OS-10M}\n"
        "}"
    ),
}

# Populated by on_config.
MARKDOWN = None


class BenchmarkError(Exception):
    """A problem in the sources of the benchmark page."""


def _require(condition, message):
    if not condition:
        raise BenchmarkError(message)


def _catalog():
    """Models of the catalog page, by adapter class."""
    sys.path.insert(0, str(HERE))
    try:
        import foundation_catalog
    finally:
        sys.path.remove(str(HERE))
    try:
        return {m["info"].adapter: m for m in foundation_catalog._load()}
    except foundation_catalog.CatalogError as exc:
        raise BenchmarkError(str(exc)) from exc


def _read(name, **kwargs):
    path = RESULTS / f"summary_{name}.csv"
    _require(path.is_file(), f"{path.relative_to(ROOT)} not found: run summarize.py")
    return pd.read_csv(path, **kwargs)


def _signed(value, digits=1):
    """A change in %, with its sign."""
    # `+ 0.0` turns a rounded -0 into 0
    value = round(float(value), digits) + 0.0
    return f"{value:+.{digits}f}%".replace("-", "&minus;")


def _percent(value, digits=1):
    """A reduction in %: only the negative ones carry a sign."""
    value = round(float(value), digits) + 0.0
    return f"{value:.{digits}f}%".replace("-", "&minus;")


def _device(device):
    """Device of a run as the reader knows it."""
    device = str(device)
    if device.startswith("mps"):
        return "Apple GPU"
    if device.startswith("cuda"):
        return "NVIDIA GPU"
    return "CPU" if device == "cpu" else device


def _run(r):
    """Note of a model that did not run every case."""
    if r["cases_run"] == r["cases"]:
        return ""
    return f' ({int(r["cases_run"])} of {int(r["cases"])} cases)'


def _reason(reason):
    """Reason a case was not run: of an error, only its class."""
    reason = str(reason).splitlines()[0]
    if reason.startswith("error: "):
        name = reason.removeprefix("error: ").split("(")[0]
        return f"Error: <code>{_esc(name)}</code>"
    words = reason.split()
    if words[-1] == "seconds" and words[-2].isdigit():
        reason = " ".join(words[:-2]) + f" {int(words[-2]) // 60} minutes"
    return reason[0].upper() + reason[1:]


def _time(seconds):
    """Time of a run, with the precision of an order of magnitude."""
    seconds = float(seconds)
    if seconds < 100:
        return f"{seconds:.0f} s"
    if seconds < 3600:
        return f"{seconds / 60:.0f} min"
    hours, minutes = divmod(round(seconds / 60), 60)
    return f"{hours} h {minutes} min" if minutes else f"{hours} h"


def _less(rel):
    """Error below that of the seasonal naive, in %."""
    return (1 - rel) * 100


def _labels(adapters, catalog):
    """
    Short name of each model_id: that of its model, plus what its id adds when
    several checkpoints of the model are measured (Chronos-2 small), or the
    name its license asks for (`NAMES`).
    """
    names = [catalog[a]["name"] for a in adapters.values()]
    labels = {}
    for model_id, a in adapters.items():
        name, tail = catalog[a]["name"], model_id.split("/")[1]
        if names.count(name) > 1 and tail.lower().startswith(name.lower() + "-"):
            name += " " + tail[len(name) + 1:]
        labels[model_id] = NAMES.get(model_id, name)
    return labels


def _restricted(model_id, adapters, catalog):
    return catalog[adapters[model_id]]["info"].commercial_use_restricted


def _account(model_id, adapters, catalog):
    info = catalog[adapters[model_id]]["info"]
    return info.requires_hf_auth or info.requires_provider_auth


def _esc(text):
    return html.escape(str(text), quote=True)


def _model_cell(model_id, adapters, catalog, labels, ids=True):
    """Header cell of a row: the name of the model, linked to the catalog, and its id."""
    m = catalog[adapters[model_id]]
    code = f"<code>{_esc(model_id)}</code>" if ids else ""
    return (f'<th scope="row"><a href="foundation-models-catalog.html#{m["key"]}">'
            f'{_esc(labels[model_id])}</a>{code}</th>')


# Shown only where a table does not fit and scrolls
TABLE_SWIPE = '<p class="skf-fb skf-fb-swipe">Scroll sideways to see the whole table</p>'


def _html_table(head, rows, cls=""):
    """Table with the style of the page: `head` and each row are lists of cells."""
    cls = f"skf-fb-table {cls}".strip()
    return (f'<div class="skf-fb skf-fb-scroll"><table class="{cls}"><thead><tr>'
            + "".join(head) + "</tr></thead><tbody>"
            + "".join("<tr>" + "".join(row) + "</tr>" for row in rows)
            + "</tbody></table></div>" + TABLE_SWIPE)


class _Interval:
    """
    Small charts of a column of intervals, one per row and all on the same
    scale: a line for the interval, a point for the value and a rule at zero.
    """

    height, pad = 22, 16

    def __init__(self, lows, highs, width=190):
        self.width = width
        self.low, self.high = min(min(lows), 0.0), max(max(highs), 0.0)
        span = self.high - self.low
        self.step = next(s for s in (1, 2, 5, 10, 20, 50, 100) if span / s <= 4.5)

    def x(self, value):
        inner = self.width - 2 * self.pad
        return self.pad + (value - self.low) / (self.high - self.low) * inner

    def _svg(self, cls, body, height):
        return (f'<svg class="{cls}" viewBox="0 0 {self.width} {height}" '
                f'width="{self.width}" height="{height}" aria-hidden="true">'
                f"{body}</svg>")

    def axis(self):
        """Scale of the column, for its header."""
        first = math.ceil(self.low / self.step) * self.step
        ticks = range(first, math.floor(self.high / self.step) * self.step + 1, self.step)
        body = "".join(
            f'<text class="skf-fb-tick" x="{self.x(tick):.1f}" y="11" '
            f'text-anchor="middle">{"0" if tick == 0 else _signed(tick, 0)}</text>'
            for tick in ticks
        )
        return self._svg("skf-fb-ci skf-fb-ci-axis", body, 14)

    def mark(self, point, low=None, high=None):
        """Chart of a row. Without an interval, only the point."""
        y = self.height / 2
        body = (f'<line class="skf-fb-ci-zero" x1="{self.x(0):.1f}" '
                f'x2="{self.x(0):.1f}" y1="0" y2="{self.height}"/>')
        if low is not None:
            body += (f'<line class="skf-fb-ci-line" x1="{self.x(low):.1f}" '
                     f'x2="{self.x(high):.1f}" y1="{y}" y2="{y}"/>')
        body += f'<circle class="skf-fb-ci-dot" cx="{self.x(point):.1f}" cy="{y}" r="4.5"/>'
        return self._svg("skf-fb-ci", body, self.height)

    def cell(self, point, low, high):
        """Cell of a row: the chart, the value and its interval."""
        return (f'<td class="skf-fb-ci-cell">{self.mark(point, low, high)}'
                f'<span class="skf-fb-ci-text"><span class="skf-fb-value">'
                f'{_signed(point)}</span><span class="skf-fb-sub">{_signed(low)} to '
                f'{_signed(high)}</span></span></td>')

    def head(self, title, note=""):
        """Header of the column: its title and the scale of the charts."""
        return (f'<th class="skf-fb-ci-cell">{title}<span class="skf-fb-sub">{note}'
                f'Value and 95% interval</span>{self.axis()}</th>')


# ---------------------------------------------------------------------------
# Figures. Each one is a block of HTML without blank lines, so that Markdown
# leaves it as it is. Colors and sizes are in
# docs/stylesheets/foundation-benchmark.css.
# ---------------------------------------------------------------------------

def _checkpoints(view, adapters, catalog):
    """Sentence about the models measured with several checkpoints."""
    text = ""
    for adapter in dict.fromkeys(adapters[m] for m in view.index):
        ids = [m for m in view.index if adapters[m] == adapter]
        default = catalog[adapter]["info"].default_model_id
        if len(ids) < 2 or default not in ids:
            continue
        others = " and ".join(f"`{m}`" for m in ids if m != default)
        text += (f' {catalog[adapter]["name"]} is measured with {len(ids)} '
                 f"checkpoints: `{default}`, its default in skforecast, and {others}.")
    return text


def _tiles(static):
    less = _less(static["rel_mase"])
    tiles = [
        (static["adapter"].nunique(), "models, one interface"),
        (int(static["cases"].iloc[0]), "cases on public datasets, from hourly to quarterly"),
        (f"{less.min():.0f}% to {less.max():.0f}%",
         "less error than the seasonal naive forecast, without training"),
    ]
    cells = "".join(
        f'<div class="skf-fb-tile"><span class="skf-fb-tile-value">{value}</span>'
        f'<span class="skf-fb-tile-label">{label}</span></div>'
        for value, label in tiles
    )
    return f'<div class="skf-fb skf-fb-tiles">{cells}</div>'


# The three views of the results. The controls of the page choose one; without
# JavaScript the first one is shown.
VIEWS = {
    "naive": "the seasonal naive",
    "naive-exog": "the seasonal naive",
    "lightgbm": "LightGBM",
}
# What the figures of the cards are in each view, in one line under them
PICK_TEXT = {
    "naive": "Less error than the seasonal naive, with the series only.",
    "naive-exog": "Less error than the seasonal naive, with exogenous variables.",
    "lightgbm": "Less error than LightGBM, both with exogenous variables.",
}
# What each view shows, in one line under the controls
VIEW_TEXT = {
    "naive": "Foundation models with the series only, against the seasonal naive.",
    "naive-exog": "Foundation models with exogenous variables, against the "
                  "seasonal naive.",
    "lightgbm": "Foundation models against LightGBM, both with exogenous variables.",
}


def _views(static, with_exog):
    """
    Results of each view, best model first: `rel` is the error relative to the
    baseline of the view. The checkpoint pretrained on synthetic data is the
    reference of the leakage test, not a model to choose: it stays in the
    tables of the details.
    """
    shared = static[["memory_gb", "device"]]
    plain = static[["rel_mase", "seconds", "cases_run", "cases", "tied_with_best"]]
    exog = with_exog[["rel_mase", "seconds", "cases_run", "cases", "tied_with_best"]]
    lightgbm = exog.assign(rel_mase=with_exog["rel_lightgbm"])
    views = {}
    for key, frame in (("naive", plain), ("naive-exog", exog), ("lightgbm", lightgbm)):
        frame = frame.rename(columns={"rel_mase": "rel"}).join(shared)
        views[key] = frame.loc[frame.index != SYNTHETIC].sort_values("rel")
    return views


def _switch(blocks):
    """The same block for each view: only one is shown."""
    return '<div class="skf-fb-views">' + "".join(
        f'<div data-view="{key}"{"" if i == 0 else " hidden"}>{block}</div>'
        for i, (key, block) in enumerate(blocks.items())
    ) + "</div>"


def _controls(n_exog):
    """Controls of the views. Hidden until the script of the page shows them."""
    return (
        '<div class="skf-fb skf-fb-controls" hidden>'
        '<fieldset class="skf-fb-seg"><legend>Compare with</legend>'
        '<label><input type="radio" name="skf-fb-baseline" value="naive" checked>'
        "<span>Seasonal naive</span></label>"
        '<label><input type="radio" name="skf-fb-baseline" value="lightgbm">'
        "<span>LightGBM</span></label></fieldset>"
        '<label class="skf-fb-check"><input type="checkbox" name="skf-fb-exog">'
        f"<span>Use exogenous variables in the {n_exog} cases that have them</span>"
        "</label>"
        '<p class="skf-fb-status" aria-live="polite"'
        + "".join(f' data-{key}="{_esc(text)}"' for key, text in VIEW_TEXT.items())
        + f'>{VIEW_TEXT["naive"]}</p></div>'
    )


def _figure(chart, caption=""):
    """A chart in its box, with its note under the box."""
    caption = f"<figcaption>{caption}</figcaption>" if caption else ""
    return (f'<figure class="skf-fb skf-fb-figure"><div class="skf-fb-chart">{chart}'
            f"</div>{caption}</figure>")


def _mark(x, y, restricted, complete, size=6.5):
    """Mark of a model: a circle or a square (license), hollow when it left cases out."""
    cls = "skf-fb-m skf-fb-r" if restricted else "skf-fb-m skf-fb-a"
    cls += "" if complete else " skf-fb-open"
    if restricted:
        return (f'<rect class="{cls}" x="{x - size + 0.5:.1f}" y="{y - size + 0.5:.1f}" '
                f'width="{2 * size - 1}" height="{2 * size - 1}" rx="1.5"/>')
    return f'<circle class="{cls}" cx="{x:.1f}" cy="{y:.1f}" r="{size}"/>'


def _place_labels(points, bounds):
    """
    Position of the name of each point, next to it and without covering the
    other points or names: the candidate with the least overlap, in order.
    """
    x_min, y_min, x_max, y_max = bounds
    boxes = [(p["x"] - 9, p["y"] - 9, p["x"] + 9, p["y"] + 9) for p in points]

    def overlap(box):
        total = 0.0
        for other in boxes:
            w = min(box[2], other[2]) - max(box[0], other[0])
            h = min(box[3], other[3]) - max(box[1], other[1])
            total += max(w, 0) * max(h, 0)
        out = (max(x_min - box[0], 0) + max(box[2] - x_max, 0)
               + max(y_min - box[1], 0) + max(box[3] - y_max, 0))
        return total + 50 * out

    for p in sorted(points, key=lambda p: -p["y"]):
        width = 6.3 * len(p["label"]) + 4
        candidates = [
            (p["x"] + 11, p["y"] + 4, "start"), (p["x"] - 11, p["y"] + 4, "end"),
            (p["x"], p["y"] - 12, "middle"), (p["x"], p["y"] + 21, "middle"),
            (p["x"] + 9, p["y"] - 9, "start"), (p["x"] + 9, p["y"] + 17, "start"),
            (p["x"] - 9, p["y"] - 9, "end"), (p["x"] - 9, p["y"] + 17, "end"),
        ]
        best = None
        for tx, ty, anchor in candidates:
            left = {"start": tx, "end": tx - width, "middle": tx - width / 2}[anchor]
            box = (left, ty - 11, left + width, ty + 3)
            score = overlap(box)
            if best is None or score < best[0] - 1e-9:
                best = (score, tx, ty, anchor, box)
        p["tx"], p["ty"], p["anchor"] = best[1], best[2], best[3]
        boxes.append(best[4])


TIME_TICKS = [(10, "10 s"), (30, "30 s"), (60, "1 min"), (300, "5 min"),
              (900, "15 min"), (3600, "1 h"), (10800, "3 h"), (36000, "10 h")]


def _limits(views):
    """
    Limits of the axes of the chart of error and time, the same for every view
    so that only the marks move when the reader changes it: from the tick under
    the fastest model to the tick over the slowest one, plus a margin.
    """
    seconds = pd.concat([view["seconds"] for view in views.values()])
    less = pd.concat([_less(view["rel"]) for view in views.values()])
    low = max(value for value, _ in TIME_TICKS if value <= seconds.min())
    high = min(value for value, _ in TIME_TICKS if value >= seconds.max())
    return (math.log10(low * 0.85), math.log10(high * 1.15),
            math.floor(less.min() / 5) * 5, math.ceil((less.max() + 1) / 5) * 5)


def _scatter(view, baseline, adapters, catalog, limits):
    """Error against time: one mark per model, with its name."""
    labels = _labels(adapters, catalog)
    width, height = 820, 480
    left, right, top, bottom = 62, 22, 40, 58
    lx0, lx1, y0, y1 = limits

    def sx(value):
        return left + (math.log10(value) - lx0) / (lx1 - lx0) * (width - left - right)

    def sy(value):
        return height - bottom - (value - y0) / (y1 - y0) * (height - top - bottom)

    n_cases = int(view["cases"].iloc[0])
    parts = [
        f'<svg class="skf-fb-svg" viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="Error reduction of each model against {baseline} and the '
        f'time it takes: the values are in the table All the models">'
    ]
    for tick in range(int(y0), int(y1) + 1, 5):
        y = sy(tick)
        parts.append(f'<line class="skf-fb-grid" x1="{left}" x2="{width - right}" '
                     f'y1="{y:.1f}" y2="{y:.1f}"/>')
        parts.append(f'<text class="skf-fb-tick" x="{left - 9}" y="{y + 4:.1f}" '
                     f'text-anchor="end">{tick}%</text>')
    for value, text in TIME_TICKS:
        if not lx0 <= math.log10(value) <= lx1:
            continue
        x = sx(value)
        parts.append(f'<line class="skf-fb-grid" x1="{x:.1f}" x2="{x:.1f}" '
                     f'y1="{top}" y2="{height - bottom}"/>')
        parts.append(f'<text class="skf-fb-tick" x="{x:.1f}" y="{height - bottom + 18}" '
                     f'text-anchor="middle">{text}</text>')
    parts.append(f'<line class="skf-fb-axis" x1="{left}" x2="{width - right}" '
                 f'y1="{height - bottom}" y2="{height - bottom}"/>')
    parts.append(f'<text class="skf-fb-axis-title" x="{(left + width - right) / 2:.0f}" '
                 f'y="{height - 12}" text-anchor="middle">Total time to run the '
                 f'{n_cases} cases (logarithmic scale)</text>')
    parts.append(f'<text class="skf-fb-axis-title" x="{left - 46}" y="{top - 22}">'
                 f'Error reduction vs. {baseline} (higher is better)</text>')
    parts.append(f'<text class="skf-fb-hint" x="{left + 14}" y="{top + 22}">'
                 f'&#8598; better: less error, less time</text>')

    points = []
    for model_id, r in view.iterrows():
        complete = r["cases_run"] == r["cases"]
        tip = [
            labels[model_id],
            f"{_less(r['rel']):.1f}% less error than {baseline}",
            f"{_time(r['seconds'])} in total, on {_device(r['device'])}"
            + ("" if complete else f" ({int(r['cases_run'])} of {n_cases} cases)"),
            f"Up to {r['memory_gb']:.1f} GB of memory",
            "Commercial use restricted"
            if _restricted(model_id, adapters, catalog) else "Commercial use allowed",
        ]
        points.append({
            "x": sx(r["seconds"]), "y": sy(_less(r["rel"])),
            "label": labels[model_id], "tip": "|".join(tip),
            "restricted": _restricted(model_id, adapters, catalog), "complete": complete,
        })
    # Two models on the same spot share their name tag
    merged = []
    for p in points:
        near = next((m for m in merged
                     if math.hypot(m["x"] - p["x"], m["y"] - p["y"]) < 10), None)
        if near is None:
            merged.append(p)
        else:
            near.setdefault("twins", []).append(p)
            near["label"] += " / " + p["label"]
    _place_labels(merged, (left + 2, top + 2, width - right - 2, height - bottom - 2))
    for p in merged:
        for q in [p, *p.get("twins", [])]:
            parts.append(
                f'<g class="skf-fb-pt" tabindex="0" data-tip="{_esc(q["tip"])}">'
                f'<circle class="skf-fb-hit" cx="{q["x"]:.1f}" cy="{q["y"]:.1f}" r="14"/>'
                + _mark(q["x"], q["y"], q["restricted"], q["complete"]) + "</g>"
            )
        parts.append(f'<text class="skf-fb-label" x="{p["tx"]:.1f}" y="{p["ty"]:.1f}" '
                     f'text-anchor="{p["anchor"]}">{_esc(p["label"])}</text>')
    parts.append("</svg>")
    legend = (
        '<div class="skf-fb-legend">'
        '<span><svg viewBox="0 0 14 14" aria-hidden="true">'
        + _mark(7, 7, False, True, 5) + "</svg>Commercial use allowed</span>"
        '<span><svg viewBox="0 0 14 14" aria-hidden="true">'
        + _mark(7, 7, True, True, 5) + "</svg>Commercial use restricted</span>"
        '<span><svg viewBox="0 0 14 14" aria-hidden="true">'
        + _mark(7, 7, False, False, 5) + '</svg><svg viewBox="0 0 14 14" '
        'aria-hidden="true">' + _mark(7, 7, True, False, 5) + "</svg>Some cases left "
        "out, over the limit of time or memory</span></div>"
    )
    return _figure(
        legend + '<div class="skf-fb-plot">' + "".join(parts) + "</div>"
        '<p class="skf-fb-swipe">Scroll sideways to see the whole chart</p>',
        f"Times on one machine ({MACHINE}): take them as an order of magnitude. "
        "On an NVIDIA GPU the times, and the order of the models, can change.",
    )


def _picks(view, baseline, adapters, catalog):
    """A model to start with for each need, chosen from the results by a rule."""
    labels = _labels(adapters, catalog)
    fast = view["seconds"] < 120
    allowed = pd.Series(
        [not _restricted(m, adapters, catalog) for m in view.index], index=view.index
    )
    rules = [
        ("Lowest error", pd.Series(True, index=view.index)),
        ("Lowest error under two minutes", fast),
        ("Commercial use, under two minutes", allowed & fast),
        ("Commercial use, when time is not a limit", allowed),
    ]
    cards, chosen = [], []
    for title, mask in rules:
        if not mask.any():
            continue
        model_id = view.loc[mask, "rel"].idxmin()
        # The last card only adds something when it is another model
        if title == rules[-1][0] and model_id in chosen:
            continue
        chosen.append(model_id)
        r, m = view.loc[model_id], catalog[adapters[model_id]]
        license = ('<span class="skf-fb-tag skf-fb-warn">Commercial use restricted'
                   "</span>" if _restricted(model_id, adapters, catalog) else
                   '<span class="skf-fb-tag skf-fb-ok">Commercial use allowed</span>')
        account = ('<span class="skf-fb-tag skf-fb-warn">Account needed</span>'
                   if _account(model_id, adapters, catalog) else "")
        ran = f', {int(r["cases_run"])} of {int(r["cases"])} cases' if _run(r) else ""
        # The id only breaks after the slash
        code = _esc(model_id).replace("/", "/<wbr>")
        cards.append(
            f'<div class="skf-fb-pick"><span class="skf-fb-pick-need">{title}</span>'
            f'<a class="skf-fb-pick-name" href="foundation-models-catalog.html#{m["key"]}">'
            f'{_esc(labels[model_id])}</a><code>{code}</code>'
            f'<span class="skf-fb-pick-stats">'
            f'<span><strong>{_less(r["rel"]):.0f}%</strong>less error</span>'
            f'<span><strong>{_time(r["seconds"])}</strong>total time{ran}</span></span>'
            f'<span class="skf-fb-pick-tags">{license}{account}</span></div>'
        )
    return '<div class="skf-fb skf-fb-picks">' + "".join(cards) + "</div>"


def _board(view, baseline, adapters, catalog):
    """Every model in one table: error as a bar, time, memory, license and account."""
    labels = _labels(adapters, catalog)
    top = _less(view["rel"]).max()
    rows = []
    for position, (model_id, r) in enumerate(view.iterrows()):
        less = _less(r["rel"])
        medal = ""
        if position == 0:
            medal = '<span class="skf-fb-medal skf-fb-first">1st</span>'
        elif r["tied_with_best"]:
            medal = ('<span class="skf-fb-medal" title="The 95% interval of its gap '
                     'to the first model includes zero">&asymp; 1st</span>')
        note = (f'<span class="skf-fb-sub">{int(r["cases_run"])} of '
                f'{int(r["cases"])} cases</span>' if _run(r) else "")
        license = ('<span class="skf-fb-tag skf-fb-warn">Restricted</span>'
                   if _restricted(model_id, adapters, catalog) else
                   '<span class="skf-fb-tag skf-fb-ok">Allowed</span>')
        account = ('<span class="skf-fb-tag skf-fb-warn">Needed</span>'
                   if _account(model_id, adapters, catalog) else
                   '<span class="skf-fb-none">Not needed</span>')
        rows.append(
            "<tr>" + _model_cell(model_id, adapters, catalog, labels)
            + f'<td class="skf-fb-error"><span class="skf-fb-bar" aria-hidden="true">'
            f'<span style="width:{less / top * 100:.1f}%"></span></span>'
            f'<span class="skf-fb-value">{less:.1f}%</span>' + medal + note + "</td>"
            f'<td class="skf-fb-num">{_time(r["seconds"])}'
            f'<span class="skf-fb-sub">{_device(r["device"])}</span></td>'
            f'<td class="skf-fb-num">{r["memory_gb"]:.1f} GB</td>'
            f"<td>{license}</td><td>{account}</td></tr>"
        )
    head = (f"<tr><th>Model</th><th>Error reduction vs. {baseline}</th>"
            '<th class="skf-fb-num">Total time</th>'
            '<th class="skf-fb-num">Peak memory</th>'
            "<th>Commercial use</th><th>Account</th></tr>")
    return ('<div class="skf-fb skf-fb-scroll"><table class="skf-fb-table">'
            f"<thead>{head}</thead><tbody>" + "".join(rows) + "</tbody></table></div>"
            + TABLE_SWIPE)


def _dumbbell(exog, adapters, catalog):
    """Error of each model with and without the variables known in advance."""
    labels = _labels(adapters, catalog)
    plain, with_exog = _less(exog["rel_mase_plain"]), _less(exog["rel_mase_exog"])
    width, row, right, top = 820, 26, 60, 30
    left = round(6.6 * max(len(labels[m]) for m in exog.index)) + 26
    height = top + row * len(exog) + 58
    low = math.floor(min(plain.min(), with_exog.min()) / 5) * 5
    high = math.ceil(max(plain.max(), with_exog.max()) / 5) * 5

    def sx(value):
        return left + (value - low) / (high - low) * (width - left - right)

    parts = [
        f'<svg class="skf-fb-svg" viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="Error of each model with and without the variables known '
        f'in advance">'
    ]
    for tick in range(int(low), int(high) + 1, 5):
        x = sx(tick)
        parts.append(f'<line class="skf-fb-grid" x1="{x:.1f}" x2="{x:.1f}" y1="{top - 8}" '
                     f'y2="{height - 54}"/>')
        parts.append(f'<text class="skf-fb-tick" x="{x:.1f}" y="{height - 36}" '
                     f'text-anchor="middle">{tick}%</text>')
    parts.append(f'<text class="skf-fb-axis-title" x="{(left + width - right) / 2:.0f}" '
                 f'y="{height - 10}" text-anchor="middle">Error reduction vs. the '
                 f'seasonal naive in the {int(exog["cases"].iloc[0])} cases with '
                 f'exogenous variables (higher is better)</text>')
    for i, (model_id, r) in enumerate(exog.iterrows()):
        y = top + row * i + row / 2
        a, b = sx(plain[model_id]), sx(with_exog[model_id])
        ran = "" if r["cases_run"] == r["cases"] else (
            f"|{int(r['cases_run'])} of {int(r['cases'])} cases run")
        tip = (f"{labels[model_id]}|{with_exog[model_id]:.1f}% less error with the "
               f"variables|{plain[model_id]:.1f}% with the series only|They help in "
               f"{int(r['better'])} of {int(r['cases_run'])} cases{ran}")
        parts.append(
            f'<g class="skf-fb-pt" tabindex="0" data-tip="{_esc(tip)}">'
            f'<rect class="skf-fb-hit" x="0" y="{y - row / 2:.1f}" width="{width}" '
            f'height="{row}"/>'
            f'<text class="skf-fb-label" x="{left - 14}" y="{y + 4:.1f}" '
            f'text-anchor="end">{_esc(labels[model_id])}</text>'
            f'<line class="skf-fb-link" x1="{a:.1f}" x2="{b:.1f}" y1="{y:.1f}" '
            f'y2="{y:.1f}"/>'
            f'<circle class="skf-fb-m skf-fb-before" cx="{a:.1f}" cy="{y:.1f}" r="5"/>'
            f'<circle class="skf-fb-m skf-fb-a" cx="{b:.1f}" cy="{y:.1f}" r="6"/>'
            f'<text class="skf-fb-value-label" x="{max(a, b) + 12:.1f}" y="{y + 4:.1f}">'
            f'{with_exog[model_id]:.0f}%</text></g>'
        )
    parts.append("</svg>")
    legend = (
        '<div class="skf-fb-legend">'
        '<span><svg viewBox="0 0 14 14" aria-hidden="true"><circle class="skf-fb-m '
        'skf-fb-before" cx="7" cy="7" r="4.5"/></svg>Series only</span>'
        '<span><svg viewBox="0 0 14 14" aria-hidden="true"><circle class="skf-fb-m '
        'skf-fb-a" cx="7" cy="7" r="5"/></svg>With exogenous variables'
        "</span></div>"
    )
    return _figure(legend + '<div class="skf-fb-plot">' + "".join(parts) + "</div>")


def _versus(classical):
    """In how many cases the median of the foundation models beats each classical model."""
    tiles = []
    for name in ("LightGBM", "AutoARIMA", "AutoETS"):
        if name not in classical.columns:
            continue
        both = classical.loc[classical[name].notna()]
        wins = int((both["median_foundation"] < both[name]).sum())
        tiles.append(
            f'<div class="skf-fb-tile"><span class="skf-fb-tile-value">{wins}'
            f'<small> of {len(both)}</small></span>'
            f'<span class="skf-fb-meter" aria-hidden="true">'
            f'<span style="width:{wins / len(both) * 100:.0f}%"></span></span>'
            f'<span class="skf-fb-tile-label">cases where the median of the '
            f'foundation models has less error than <strong>{name}</strong></span>'
            f"</div>"
        )
    return '<div class="skf-fb skf-fb-tiles">' + "".join(tiles) + "</div>"


def _details(title, *blocks):
    """Collapsed block: Markdown paragraphs and blocks of HTML."""
    return (f'<details class="note" markdown="block">\n<summary>{_esc(title)}</summary>'
            "\n\n" + "\n\n".join(blocks) + "\n\n</details>")


# ---------------------------------------------------------------------------
# Tables of the collapsed blocks, with the style of the table of every model
# ---------------------------------------------------------------------------

def _numbers(static, adapters, catalog):
    """The main run in detail, for those who want every number."""
    labels = _labels(adapters, catalog)
    has_common = "rel_mase_common_context" in static.columns
    gap = (static["rel_mase"] / static["rel_mase"].iloc[0] - 1) * 100
    chart = _Interval(static["gap_low_95"], static["gap_high_95"], width=150)
    rows = []
    for position, (model_id, r) in enumerate(static.iterrows()):
        note = (f'<span class="skf-fb-sub">{int(r["cases_run"])} of '
                f'{int(r["cases"])} cases</span>' if _run(r) else "")
        if position == 0:
            interval = (f'<td class="skf-fb-ci-cell">{chart.mark(0)}'
                        '<span class="skf-fb-ci-text"><span class="skf-fb-medal '
                        'skf-fb-first">1st</span></span></td>')
        else:
            interval = chart.cell(gap[model_id], r["gap_low_95"], r["gap_high_95"])
        row = [
            _model_cell(model_id, adapters, catalog, labels, ids=False),
            f'<td class="skf-fb-num"><span class="skf-fb-value">'
            f'{_percent(_less(r["rel_mase"]))}</span>{note}</td>',
            interval,
            f'<td class="skf-fb-num">{_percent(_less(r["rel_sql"]))}</td>',
            f'<td class="skf-fb-num">{int(r["wins"])}</td>',
            f'<td class="skf-fb-num">{int(r["worse_than_naive"])}</td>',
            f'<td class="skf-fb-num">{int(r["context_length"]):,}</td>',
        ]
        if has_common:
            row.append(f'<td class="skf-fb-num">'
                       f'{_percent(_less(r["rel_mase_common_context"]))}</td>')
        rows.append(row)
    head = [
        "<th>Model</th>", '<th class="skf-fb-num">Error reduction</th>',
        chart.head("Error above that of the first model"),
        '<th class="skf-fb-num">Quantile loss reduction</th>',
        '<th class="skf-fb-num">Cases won</th>',
        '<th class="skf-fb-num">Cases worse than the seasonal naive</th>',
        '<th class="skf-fb-num">Default context</th>',
    ]
    if has_common:
        head.append('<th class="skf-fb-num">Error reduction with a context of 2048</th>')
    return _html_table(head, rows)


def _shorter_context(skipped, adapters, catalog):
    """Models that only run every case with the common context."""
    runs = skipped["run"].str.split("__ctx-", expand=True)
    default = set(runs.loc[runs[1] == "default", 0])
    common = set(runs.loc[runs[1] == "2048", 0])
    names = [catalog[adapter]["name"] for model_id, adapter in adapters.items()
             if model_id.replace("/", "__") in default - common]
    if not names:
        return ""
    names = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
    return (f" {names} only run every case with a context of 2048: a shorter "
            f"history is the way to fit a model in the time and the memory available.")


def _not_measured(static_skipped, fresh_skipped, adapters, catalog):
    """Cases each run could not finish, one row per run and reason."""
    labels = _labels(adapters, catalog)
    windows = {"pre": "2022 window", "post": "2026 window"}
    skipped = pd.concat([
        static_skipped.assign(suite="static"), fresh_skipped.assign(suite="fresh"),
    ])
    rows, order = [], []
    for (run, suite, reason), group in skipped.groupby(
        ["run", "suite", "reason"], sort=False
    ):
        model_id, _, options = run.partition("__ctx-")
        model_id = model_id.replace("__", "/")
        context, _, exog = options.partition("__")
        if suite == "fresh":
            label, position = "Data published after the weights", 3
        elif exog:
            label, position = "With exogenous variables", 2
        elif context == "default":
            label, position = "Main run", 0
        else:
            label, position = f"Context of {context}", 1
        cases = []
        for case, rows_case in group.groupby("case", sort=False):
            window = "" if suite == "static" else (
                " (both windows)" if len(rows_case) == 2
                else f' ({windows[rows_case["window"].iloc[0]]})'
            )
            cases.append(f"<code>{_esc(case)}</code>{window}")
        rows.append([
            _model_cell(model_id, adapters, catalog, labels, ids=False),
            f"<td>{label}</td>",
            f'<td class="skf-fb-wrap">{", ".join(cases)}</td>',
            f"<td>{_reason(reason)}</td>",
        ])
        order.append((list(adapters).index(model_id), position))
    rows = [row for _, row in sorted(zip(order, rows), key=lambda pair: pair[0])]
    rows += [
        [f'<th scope="row">{_esc(catalog[a]["name"])}</th>', "<td>All</td>",
         "<td>All</td>", f'<td class="skf-fb-wrap">{_esc(why)}</td>']
        for a, why in NOT_MEASURED.items()
    ]
    head = ["<th>Model</th>", "<th>Run</th>", "<th>Cases</th>", "<th>Reason</th>"]
    return _html_table(head, rows)


def _classical(classical, adapters, catalog):
    """
    Error reduction of the median of the foundation models and of the classical
    models in each case, with the lowest error of the case highlighted. The best
    foundation model is apart: it is chosen after seeing the results.
    """
    labels = _labels(adapters, catalog)
    names = [c for c in ("LightGBM", "AutoARIMA", "AutoETS") if c in classical.columns]
    compared = ["median_foundation", *names]
    rows = []
    for case, r in classical.iterrows():
        best = r[compared].astype(float).idxmin()
        exog = ('<span class="skf-fb-sub">with exogenous variables</span>'
                if r["exog"] else "")
        row = [f'<th scope="row"><code>{_esc(case)}</code>{exog}</th>']
        for name in compared:
            if pd.isna(r[name]):
                row.append('<td class="skf-fb-num skf-fb-none">not run</td>')
                continue
            value = _percent(_less(r[name]))
            if name == best:
                value = f'<span class="skf-fb-best">{value}</span>'
            row.append(f'<td class="skf-fb-num">{value}</td>')
        row.append(f'<td class="skf-fb-num">{_percent(_less(r["best_foundation"]))}'
                   f'<span class="skf-fb-sub">'
                   f'{_esc(labels[r["best_foundation_model"]])}</span></td>')
        rows.append(row)
    head = ["<th>Case</th>",
            '<th class="skf-fb-num">Median of the foundation models</th>']
    head += [f'<th class="skf-fb-num">{name}</th>' for name in names]
    head.append('<th class="skf-fb-num">Best foundation model</th>')
    return _html_table(head, rows)


def _fresh(fresh, adapters, catalog):
    """
    What each model loses from the 2022 window to the 2026 one beyond the
    reference, in the order of the main table: the test does not rank the
    models. Returns the table and the names of the models that could not be
    compared.
    """
    labels = _labels(adapters, catalog)
    compared = fresh.loc[[m for m in adapters if m in fresh.index]]
    compared = compared.loc[compared["extra_loss"].notna()]
    chart = _Interval(compared["extra_loss_low_95"], compared["extra_loss_high_95"])
    rows = [
        [_model_cell(model_id, adapters, catalog, labels),
         chart.cell(r["extra_loss"], r["extra_loss_low_95"], r["extra_loss_high_95"]),
         f'<td>{r["weights_last_modified"]}</td>']
        for model_id, r in compared.iterrows()
    ]
    head = [
        "<th>Model</th>",
        chart.head("Extra error on unseen data (2026 vs. 2022)",
                   "Beyond that of the reference. "),
        "<th>Last change of its weights</th>",
    ]
    left_out = [labels[m] for m in fresh.index
                if pd.isna(fresh.loc[m, "extra_loss"]) and m != SYNTHETIC]
    return _html_table(head, rows), left_out


def _versions(static, adapters, catalog):
    """
    What was measured and when: the licenses of some models ask for the version
    and the date of the evaluation next to any published result.
    """
    labels = _labels(adapters, catalog)
    rows = [
        [_model_cell(model_id, adapters, catalog, labels),
         f'<td><code>{_esc(str(r["weights_revision"])[:10])}</code></td>',
         f'<td>{r["weights_last_modified"]}</td>', f'<td>{r["date"]}</td>']
        for model_id, r in static.iterrows()
    ]
    head = ["<th>Model</th>", "<th>Revision of the weights</th>",
            "<th>Last change of the weights</th>", "<th>Date of the run</th>"]
    return _html_table(head, rows)


def _licenses(static, adapters, catalog):
    """License of each model, with its link, and the citations they ask for."""
    labels = _labels(adapters, catalog)
    rows = []
    for model_id in static.index:
        info = catalog[adapters[model_id]]["info"]
        use = "Restricted" if info.commercial_use_restricted else "Allowed"
        # The Hub tags as "other" a license without a name of its own
        name = "Own license" if info.license == "other" else info.license
        rows.append([
            _model_cell(model_id, adapters, catalog, labels),
            f'<td><a href="{_esc(info.license_url)}">{_esc(name)}</a></td>',
            f"<td>{use}</td>",
        ])
    head = ["<th>Model</th>", "<th>License of the weights</th>",
            "<th>Commercial use</th>"]
    blocks = [_html_table(head, rows)]
    for model_id, citation in CITATIONS.items():
        if model_id in static.index:
            blocks.append(
                f"{labels[model_id]} is cited as its license asks of a published "
                "benchmark:"
            )
            blocks.append(f"<pre><code>{_esc(citation)}</code></pre>")
    return blocks


def render():
    """Markdown that replaces the marker of the page."""
    catalog = _catalog()
    static = _read("static", index_col="model")
    stability = _read("static_stability")
    adapters = static["adapter"].to_dict()
    measured = set(adapters.values())
    missing = sorted(set(catalog) - measured - set(NOT_MEASURED))
    _require(not missing,
             f"no result of the adapter(s) {missing} in summary_static.csv: run the "
             f"benchmark for them (benchmarks/foundation_models/README.md) or add them "
             f"to NOT_MEASURED of tools/docs/hooks/foundation_benchmark.py")
    unknown = sorted(set(adapters.values()) - set(catalog))
    _require(not unknown, f"summary_static.csv: {unknown} are not registered adapters")

    static_skipped = _read("static_skipped")
    fresh_skipped = _read("fresh_skipped", dtype={"window": "string"})
    exog = _read("static_exog", index_col="model")
    views = _views(static, _read("static_with_exog", index_col="model"))
    main = views["naive"]
    n_cases, n_exog = int(static["cases"].iloc[0]), int(exog["cases"].iloc[0])
    s = stability.iloc[0]
    tied = int(main["tied_with_best"].iloc[1:].sum())

    best_less = f"{_less(main['rel'].min()):.0f}%"
    first_date, last_date = static["date"].min(), static["date"].max()
    run_dates = (f"on {last_date}" if first_date == last_date
                 else f"between {first_date} and {last_date}")

    def each(block):
        return _switch({key: block(views[key], VIEWS[key], adapters, catalog)
                        for key in VIEWS})

    parts = [
        _tiles(static),
        "## Error and time { #results }",
        f"Each mark is a model with its default arguments, run {run_dates}. "
        f"Its error (MASE) is compared with that of the seasonal naive forecast, "
        f"which repeats the last season of each series and is the baseline any model "
        f"should beat: {best_less} means {best_less} less error than it, on "
        f"average over the {n_cases} cases. "
        f"Higher is less error; to the left is less time. The fastest model takes "
        f"{_time(main['seconds'].min())} and the slowest {_time(main['seconds'].max())}: "
        f"the time weighs as much as the error when choosing.",
        _controls(n_exog),
        each(lambda *args: _scatter(*args, limits=_limits(views))),
        "LightGBM is the model of the study behind [Which forecaster should I use?]"
        "(../quick-start/choose-a-forecaster.md): one configuration, no tuning, with "
        "the exogenous variables of the cases that have them."
        + _checkpoints(main, adapters, catalog),
        "## Where to start { #start }",
        "A model to try first for each need, taken from the results above.",
        each(_picks),
        _switch({key: f'<p class="skf-fb skf-fb-note">{text} Total time to run the '
                      f"{n_cases} cases.</p>" for key, text in PICK_TEXT.items()}),
        f"**They are a starting point, not a podium.** With the series only, {tied} "
        f"of the other {len(main) - 1} models cannot be told apart from the first "
        f"one, and {int(s['models_that_win_a_case'])} models have the lowest error in "
        f"at least one of the {n_cases} cases. Which one wins is decided by your "
        f"data: [compare them on it](#compare-the-models-on-your-data).",
        "## All the models { #models }",
        each(_board),
        '<p class="skf-fb skf-fb-note"><span class="skf-fb-medal">&asymp; 1st</span> '
        "The 95% interval of its gap to the first model includes zero: with other "
        "datasets the order could be another.</p>",
    ]

    # A model without covariates ignores them: its two runs are the same
    exog = exog.loc[[catalog[adapters[m]]["info"].allow_exog for m in exog.index]]
    exog = exog.loc[exog.index != SYNTHETIC]
    gain = (1 - exog["rel_mase_exog"] / exog["rel_mase_plain"]) * 100
    without = sorted({catalog[a]["name"] for a in adapters.values()
                      if not catalog[a]["info"].allow_exog})
    without = " and ".join(without) if len(without) < 3 else (
        ", ".join(without[:-1]) + " and " + without[-1])
    parts += [
        "## If you have variables known in advance, use them { #exog }",
        f"{n_exog} of the cases have exogenous variables known over the forecast "
        f"horizon (weather, calendar). In them, the {len(exog)} models that accept "
        f"exogenous variables reduce their error by {gain.min():.0f}% to "
        f"{gain.max():.0f}% when they get them. {without} do not accept them.",
        _dumbbell(exog, adapters, catalog),
    ]

    classical = _read("static_classical", index_col="case")
    # Classical models of the study that are not in every case
    partial = [name for name in ("AutoARIMA", "AutoETS")
               if name in classical.columns and classical[name].isna().any()]
    parts += [
        "## Compared with LightGBM, AutoARIMA and AutoETS { #classical }",
        "The same cases, folds and metric as the study behind [Which forecaster "
        "should I use?](../quick-start/choose-a-forecaster.md), with one "
        "configuration per model and no tuning. Every model uses the variables "
        "known in advance in the cases that have them."
        + (f" {' and '.join(partial)} were run in "
           f"{int(classical[partial[0]].notna().sum())} of the {len(classical)} cases."
           if partial else ""),
        _versus(classical),
        _details(
            f"The {len(classical)} cases, one by one",
            "Each number is how much less error (MASE) a model has than the seasonal "
            "naive forecast in that case; a negative number is more error than it. "
            "The first column is the median of the foundation models in the case. "
            "The best foundation model is apart, since it is chosen after seeing "
            "the results.",
            '<p class="skf-fb skf-fb-key"><strong>Error reduction vs. the seasonal '
            'naive</strong> (higher is better) <span class="skf-fb-best" '
            'aria-hidden="true">&nbsp;&nbsp;&nbsp;&nbsp;</span> Lowest error of the '
            "case among the first four columns</p>",
            _classical(classical, adapters, catalog),
        ),
    ]

    fresh = _read("fresh", index_col="model")
    _require(SYNTHETIC in fresh.index and "extra_loss" in fresh.columns,
             f"summary_fresh.csv: no result of {SYNTHETIC}, the reference of the test")
    fresh_table, left_out = _fresh(fresh, adapters, catalog)
    compared = int(fresh["extra_loss"].notna().sum())
    including = int((fresh["extra_loss_low_95"] <= 0).sum())
    largest = _signed(fresh["extra_loss"].max()).replace("&minus;", "-")
    verdict = (
        f"**No model does clearly worse on the data it cannot have seen**: the "
        f"largest difference is {largest}, and "
        + ("every interval includes zero." if including == compared else
           f"{including} of the {compared} intervals include zero. With {compared} "
           f"intervals of 95%, one that leaves it out can also be chance.")
    )
    if left_out:
        names = left_out[0] if len(left_out) == 1 else (
            ", ".join(left_out[:-1]) + " and " + left_out[-1])
        verdict += (f" {names} {'is' if len(left_out) == 1 else 'are'} not in the "
                    f"table: {'it' if len(left_out) == 1 else 'they'} could not run "
                    f"every series within the limits.")
    reference = _labels(adapters, catalog)[SYNTHETIC]
    harder = _signed(fresh.loc[SYNTHETIC, "change"]).replace("&minus;", "-")
    parts += [
        "## Details { #details }",
        _details(
            "The main run in detail",
            "The error reduction is that of the table above. The chart is how much "
            "more error a model has than the first one: when the interval crosses "
            f"zero, the {n_cases} cases cannot tell them apart. The quantile loss "
            "measures the probabilistic forecast. The last column runs every model "
            "with the same context, 2048 observations, to tell the model apart from "
            "its default context."
            + _shorter_context(static_skipped, adapters, catalog),
            _numbers(static, adapters, catalog),
        ),
        _details(
            "Had the models seen these datasets? A test with data published after them",
            "A public dataset can be among the data a model was pretrained on, and "
            "then its error on it says little. **A model that had seen a series would "
            "forecast it better than it deserves, and its error would rise on data "
            "published later**, which it cannot have seen. This test looks for that "
            "rise:",
            f"1. Every model forecasts {int(fresh['series'].iloc[0])} public series "
            "over two test windows: the same days of 2022, which it may have seen, "
            "and of 2026, published after most of the weights.\n"
            f"2. `{SYNTHETIC}` ({reference}) was pretrained on synthetic data only, "
            "so it cannot have seen any of these series: the rise of its error from "
            f"2022 to 2026 ({harder}) is how much harder 2026 is to forecast.\n"
            "3. The chart is the rise of the error of each model beyond that of the "
            "reference. Around zero, the model forecasts the data it cannot have "
            "seen as well as the 2022 ones.",
            fresh_table,
            verdict,
            "The weights of some models changed after the start of the 2026 windows "
            "(June and October 2026): for them that window is not guaranteed to be "
            "unseen.",
        ),
    ]
    if len(static_skipped) or len(fresh_skipped) or NOT_MEASURED:
        parts.append(_details(
            "Cases that a model could not run",
            "A case that a model could not run counts as the seasonal naive: an "
            "error reduction of 0%.",
            _not_measured(static_skipped, fresh_skipped, adapters, catalog),
        ))
    parts.append(_details("Version of each model and date of its run",
                          _versions(static, adapters, catalog)))
    parts.append(_details(
        "Licenses and citations",
        "The results are published for information and are not endorsed by the "
        "providers of the models. Each license applies to the weights; read it "
        "before using a model.",
        *_licenses(static, adapters, catalog),
    ))
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# MkDocs events
# ---------------------------------------------------------------------------

def on_config(config):
    from mkdocs.exceptions import PluginError

    global MARKDOWN
    try:
        MARKDOWN = render()
    except BenchmarkError as exc:
        raise PluginError(f"Benchmark of foundation models: {exc}") from exc
    return config


def on_page_markdown(markdown, page, config, files):
    if page.file.src_uri != PAGE:
        return markdown
    if MARKER not in markdown:
        from mkdocs.exceptions import PluginError
        raise PluginError(f"docs/{PAGE}: the marker {MARKER} is missing")
    return markdown.replace(MARKER, MARKDOWN)


if __name__ == "__main__":
    try:
        text = render()
        page = (ROOT / "docs" / PAGE).read_text(encoding="utf-8")
        _require(MARKER in page, f"docs/{PAGE}: the marker {MARKER} is missing")
    except BenchmarkError as error:
        sys.exit(f"Benchmark of foundation models: {error}")
    if "--print" in sys.argv:
        print(text)
    else:
        print(f"Benchmark of foundation models: {len(text) / 1024:.0f} KB of "
              f"Markdown. OK")
