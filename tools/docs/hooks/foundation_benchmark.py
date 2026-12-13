"""
MkDocs hook that renders the benchmark of the foundation models.

The page `docs/user_guides/foundation-models-benchmark.md` contains a single
`<!-- FOUNDATION-BENCHMARK -->` marker. This hook replaces it with the tables
of the benchmark and the sentences that carry a number, so that none of them
is written by hand:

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
NOT_MEASURED = {}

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


def _model(model_id, adapters, catalog):
    """Cell of a model: its name, linked to its section of the catalog, and its model_id."""
    m = catalog[adapters[model_id]]
    return f'[{m["name"]}]({CATALOG}#{m["key"]})<br>`{model_id}`'


def _pct(low, high, digits=0):
    # `+ 0.0` turns a rounded -0 into 0
    low, high = round(low, digits) + 0.0, round(high, digits) + 0.0
    return f"{low:+.{digits}f}% to {high:+.{digits}f}%"


def _device(device):
    """Device of a run as the reader knows it."""
    device = str(device)
    if device.startswith("mps"):
        return "Apple GPU"
    if device.startswith("cuda"):
        return "NVIDIA GPU"
    return "CPU" if device == "cpu" else device


def _table(header, rows, align=None):
    align = align or ["---"] * len(header)
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(align) + " |"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def _run(r):
    """Note of a model that did not run every case."""
    if r["cases_run"] == r["cases"]:
        return ""
    return f' ({int(r["cases_run"])} of {int(r["cases"])} cases)'


def _reason(reason):
    """Reason a case was not run: of an error, only its class."""
    reason = str(reason).splitlines()[0]
    if reason.startswith("error: "):
        return "Error: `" + reason.removeprefix("error: ").split("(")[0] + "`"
    words = reason.split()
    if words[-1] == "seconds" and words[-2].isdigit():
        reason = " ".join(words[:-2]) + f" {int(words[-2]) // 60} minutes"
    return reason[0].upper() + reason[1:]


def _not_measured(static_skipped, fresh_skipped, adapters, catalog):
    """Cases each run could not finish, one row per run and reason."""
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
            label, position = "With variables known in advance", 2
        elif context == "default":
            label, position = "Results", 0
        else:
            label, position = f"Context of {context}", 1
        cases = []
        for case, rows_case in group.groupby("case", sort=False):
            window = "" if suite == "static" else (
                " (both windows)" if len(rows_case) == 2
                else f' ({windows[rows_case["window"].iloc[0]]})'
            )
            cases.append(f"`{case}`{window}")
        name = catalog[adapters[model_id]]["name"]
        model = f"{name}<br>`{model_id}`"
        rows.append([model, label, ", ".join(cases), _reason(reason)])
        order.append((list(adapters).index(model_id), position))
    rows = [row for _, row in sorted(zip(order, rows), key=lambda pair: pair[0])]
    rows += [[catalog[a]["name"], "All", "All", why] for a, why in NOT_MEASURED.items()]
    return _table(["Model", "Table", "Cases", "Reason"], rows, [":--"] * 4)


def _summary(static, stability, adapters, catalog):
    n_cases = int(static["cases"].iloc[0])
    best = static.index[0]
    rows = []
    for model_id, r in static.iterrows():
        if model_id == best:
            gap, tied = "", "It is the best"
        else:
            gap = _pct(r["gap_low_95"], r["gap_high_95"])
            tied = "No" if r["tied_with_best"] else "Yes"  # told apart from the best?
        rows.append([
            _model(model_id, adapters, catalog), f'{r["rel_mase"]:.3f}{_run(r)}',
            gap, tied,
            f'{r["rel_sql"]:.3f}', int(r["wins"]), int(r["worse_than_naive"]),
        ])
    table = _table(
        ["Model", "Relative error", "Gap to the best, 95% interval",
         "Told apart from the best?", "Relative quantile loss", "Cases won",
         "Worse than the baseline"],
        rows, [":--", "--:", "--:", ":--", "--:", "--:", "--:"],
    )
    tied = int(static["tied_with_best"].iloc[1:].sum())
    s = stability.iloc[0]
    worst_gap = (static["rel_mase"].iloc[-1] / static["rel_mase"].iloc[0] - 1) * 100
    naive_gain = (1 - static["rel_mase"]) * 100
    text = [
        f"The {len(static)} models reduce the error of the seasonal naive between "
        f"{naive_gain.min():.0f}% and {naive_gain.max():.0f}%, without training. "
        f"The last model of the table has {worst_gap:.0f}% more error than the first.",
        f"**The table is not a podium.** {tied} of the other {len(static) - 1} "
        f"models cannot be told apart from the first one: the interval of their "
        f"gap includes "
        f"zero, so with other datasets the order could be another. The best "
        f"model overall is the best one in {int(s['cases_won_by_best_overall'])} of "
        f"the {n_cases} cases, and {int(s['models_that_win_a_case'])} models win at "
        f"least one. Which one wins is decided by your data.",
    ]
    return table, text, n_cases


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
    return (f" {names} only run every case with that context: a shorter history is "
            f"the way to fit a model in the time and the memory available.")


def _cost(static, adapters, catalog):
    rows = []
    has_common = "rel_mase_common_context" in static.columns
    for model_id, r in static.iterrows():
        info = catalog[adapters[model_id]]["info"]
        account = info.requires_hf_auth or info.requires_provider_auth
        row = [
            _model(model_id, adapters, catalog), f'{r["seconds"]:,.0f}{_run(r)}',
            f'{r["memory_gb"]:.1f}', _device(r["device"]),
            int(r["context_length"]),
        ]
        if has_common:
            row.append(f'{r["rel_mase_common_context"]:.3f}')
        row += ["Restricted" if info.commercial_use_restricted else "Allowed",
                "Needed" if account else "Not needed"]
        rows.append(row)
    header = ["Model", "Seconds", "Peak memory (GB)", "Device", "Default context"]
    align = [":--", "--:", "--:", ":--", "--:"]
    if has_common:
        header.append("Relative error with a context of 2048")
        align.append("--:")
    return _table(header + ["Commercial use", "Account"], rows, align + [":--", ":--"])


def _exog(exog, adapters, catalog):
    rows = []
    for model_id, r in exog.iterrows():
        rows.append([
            _model(model_id, adapters, catalog), f'{r["rel_mase_plain"]:.3f}',
            f'{r["rel_mase_exog"]:.3f}{_run(r)}',
            f'{int(r["better"])} of {int(r["cases_run"])}',
            _pct(r["change_min"] * 100, r["change_max"] * 100),
        ])
    table = _table(
        ["Model", "Relative error, series only", "Relative error, with the variables",
         "Cases where they help", "Change of the error, from best to worst case"],
        rows, [":--", "--:", "--:", "--:", "--:"],
    )
    return table, int(exog["cases"].iloc[0])


def _classical(classical):
    names = [c for c in ("LightGBM", "AutoARIMA", "AutoETS") if c in classical.columns]
    rows = []
    for case, r in classical.iterrows():
        cells = ["" if pd.isna(r[n]) else f"{r[n]:.3f}" for n in names]
        rows.append([f"`{case}`", "Yes" if r["exog"] else "No",
                     f'{r["median_foundation"]:.3f}', f'{r["best_foundation"]:.3f}', *cells])
    table = _table(
        ["Case", "Variables known in advance", "Median foundation model",
         "Best foundation model", *names],
        rows, [":--", ":--", "--:", "--:"] + ["--:"] * len(names),
    )
    counts = []
    for name in names:
        both = classical.loc[classical[name].notna()]
        wins = int((both["median_foundation"] < both[name]).sum())
        counts.append(f"{name} in {wins} of {len(both)}")
    return table, counts, len(classical)


def _fresh(fresh, adapters, catalog):
    rows, excluded = [], 0
    has_loss = "extra_loss" in fresh.columns
    for model_id, r in fresh.iterrows():
        row = [_model(model_id, adapters, catalog), f'{r["rel_mase_2022"]:.3f}',
               f'{r["rel_mase_2026"]:.3f}{_run(r)}', r["weights_last_modified"]]
        if has_loss:
            if model_id == SYNTHETIC or pd.isna(r["extra_loss"]):
                row += ["Reference" if model_id == SYNTHETIC else "", ""]
            else:
                row += [f'{r["extra_loss"]:+.1f}%',
                        _pct(r["extra_loss_low_95"], r["extra_loss_high_95"], 1)]
                excluded += int(r["extra_loss_low_95"] > 0)
        rows.append(row)
    header = ["Model", "Relative error, 2022 window", "Relative error, 2026 window",
              "Last change of the weights"]
    align = [":--", "--:", "--:", ":--"]
    if has_loss:
        header += ["Extra loss of accuracy from 2022 to 2026", "95% interval"]
        align += ["--:", "--:"]
    compared = int(fresh["extra_loss"].notna().sum()) if has_loss else 0
    return _table(header, rows, align), excluded, compared


def _versions(static, adapters, catalog):
    rows = []
    for model_id, r in static.iterrows():
        rows.append([f"`{model_id}`", f'`{str(r["weights_revision"])[:10]}`',
                     r["weights_last_modified"]])
    return _table(["Model", "Revision of the weights", "Last change"], rows,
                  [":--", ":--", ":--"])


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
    table, text, n_cases = _summary(static, stability, adapters, catalog)
    parts = [
        "## Results { #results }",
        f"Run on {static['date'].max()}. {n_cases} cases, every model with its "
        f"default arguments and the series only. The error is relative to the "
        f"seasonal naive of each case: below 1, the model beats it.",
        table,
        *text,
        "## Cost and use { #cost }",
        "Seconds for the same cases, with the device each backend chooses, on a "
        "laptop: they give the order of magnitude, not a comparison to the second. "
        "The memory is the largest of the cases the model ran. The column with a "
        "context of 2048 tells the model apart from its default context."
        + _shorter_context(static_skipped, adapters, catalog),
        _cost(static, adapters, catalog),
    ]

    exog = _read("static_exog", index_col="model")
    # A model without covariates ignores them: its two runs are the same
    exog = exog.loc[[catalog[adapters[m]]["info"].allow_exog for m in exog.index]]
    exog_table, exog_cases = _exog(exog, adapters, catalog)
    parts += [
        "## With variables known in advance { #exog }",
        f"The {exog_cases} cases with variables known over the forecast horizon "
        f"(weather, calendar), run again by the models that accept them. The "
        f"error is relative to the same seasonal naive.",
        exog_table,
    ]

    classical = _read("static_classical", index_col="case")
    classical_table, counts, n_classical = _classical(classical)
    parts += [
        "## Compared with LightGBM, AutoARIMA and AutoETS { #classical }",
        "The results of the study behind [Which forecaster should I use?]"
        "(../quick-start/choose-a-forecaster.md) on the same cases, folds and "
        "metric, with one configuration per model and no tuning. Every model uses "
        "the variables known in advance in the cases that have them. The median "
        "of the foundation models has a lower error than " + ", ".join(counts[:-1])
        + f" and {counts[-1]} of the cases where each one was run.",
        f'??? note "The {n_classical} cases, one by one"\n\n'
        + "\n".join("    " + line for line in classical_table.splitlines()),
    ]

    fresh = _read("fresh", index_col="model")
    fresh_table, excluded, compared = _fresh(fresh, adapters, catalog)
    verdict = (
        "No interval excludes zero: in these series the leakage is not detected."
        if excluded == 0 else
        f"The interval of {excluded} of the {compared} models compared is above "
        f"zero: {'it loses' if excluded == 1 else 'they lose'} more accuracy than "
        f"the reference in the 2026 window. With {compared} intervals of 95%, one "
        f"that excludes zero by a small margin can also be chance."
    )
    parts += [
        "## Data published after the weights { #fresh }",
        "A public dataset can be in the data a model was pretrained on, and then "
        "its error on it says little. These are public series downloaded in "
        "November 2026, each evaluated on two test windows over the same days of "
        "the year, one in 2022 and one in 2026, with the same length of history. "
        f"`{SYNTHETIC}` was pretrained on synthetic data only, so it cannot have "
        "seen any of them: what it loses from one window to the other is how much "
        "harder 2026 is. The last columns are what each model loses beyond that.",
        fresh_table,
        verdict + " The weights of some models changed after the start of the "
        "2026 windows (June and October 2026): for them that window is not "
        "guaranteed to be unseen.",
    ]

    skipped = static_skipped, _read("fresh_skipped", dtype={"window": "string"})
    if len(skipped[0]) or len(skipped[1]) or NOT_MEASURED:
        parts += [
            "## Not measured { #not-measured }",
            "A case that a model could not run counts as the seasonal naive, a "
            "relative error of 1.",
            _not_measured(*skipped, adapters, catalog),
        ]

    parts += [
        "## Weights of each model { #weights }",
        _versions(static, adapters, catalog),
    ]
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
