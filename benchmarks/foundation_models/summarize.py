"""
Tables of the benchmark, from the files written by `benchmark.py`. The page
"Benchmark of foundation models" of the docs is rendered from the
`results/summary_*.csv` files this script writes
(`tools/docs/hooks/foundation_benchmark.py`).

Every error is relative to the seasonal naive of the same case: below 1, the
model beats the baseline. Across cases, geometric mean. A case a model could
not run (an error, the time limit or the memory limit of `benchmark.py`)
counts as the seasonal naive, a relative error of 1, as fev-bench does: the
alternatives are to drop the case for every model or to compare means over
different cases.

Usage:
    python summarize.py            # prints the tables and writes results/summary_*.csv

After running the benchmark again, review the order of the models in the docs:
see ORDER in `tools/docs/hooks/foundation_catalog.yml`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FINDER = HERE.parent / "forecaster_finder" / "results" / "rules_runs.csv"
NAIVE = "naive"
# Reference without real data in its pretraining: it cannot have seen any series
SYNTHETIC = "autogluon/chronos-2-synth"
# Models of the forecaster finder study shown next to the foundation models
CLASSICAL = {"lgbm": "LightGBM", "arima": "AutoARIMA", "ets": "AutoETS"}
COMMON_CONTEXT = "2048"
# Cases of the forecaster finder study left out: `h2o_monthly` is the series of
# `h2o_exog_monthly`, with the same test window, and would count twice. The
# results measured with it are still in `results/static/`
DUPLICATED_CASES = ("h2o_monthly",)
# One checkpoint per model, the first of its environment in models.tsv. The
# other ones are not in the summaries: a model with several sizes would have
# several chances of being the best one, and more weight in every median
REPRESENTATIVES = (
    pd.read_csv(HERE / "models.tsv", sep="\t", names=["env", "model"])
    .groupby("env", sort=False)["model"].first().tolist()
)
N_BOOT, SEED = 5000, 123
# What identifies the machine of a run: the times of two are not comparable
MACHINE_KEYS = ["processor", "cpu_count", "memory_gb", "gpu"]
# Series of a group of the suite `fresh` to enter the leakage test
MIN_SERIES = 5


def load(suite: str, detail: bool = False) -> pd.DataFrame:
    folder = RESULTS / suite / ("detail" if detail else "")
    files = [f for f in sorted(folder.glob("*.csv")) if not f.name.endswith(".skipped.csv")]
    frames = []
    for file in files:
        frame = pd.read_csv(file, dtype={"window": "string"})
        frame["run"] = file.stem
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    data["window"] = data["window"].fillna("").astype(str)
    data = data.loc[~data["case"].isin(DUPLICATED_CASES)].reset_index(drop=True)
    if detail:
        # The files of detail do not carry the model: it is that of the run
        runs = load(suite)[["run", "model", "context", "exog"]].drop_duplicates()
        data = data.merge(runs, on="run")
    else:
        # The reference of the leakage test is only used in that test
        keep = [NAIVE, *REPRESENTATIVES, *([SYNTHETIC] if suite == "fresh" else [])]
        data = data.loc[data["model"].isin(keep)].reset_index(drop=True)
        data["context"] = data["context"].fillna("").astype(str)
    return data


def skipped(suite: str) -> pd.DataFrame:
    frames = []
    for file in sorted((RESULTS / suite).glob("*.skipped.csv")):
        frame = pd.read_csv(file, dtype={"window": "string"})
        frame["run"] = file.name.removesuffix(".skipped.csv")
        frames.append(frame)
    columns = ["case", "window", "reason", "run"]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=columns)


def environments(suite: str) -> pd.DataFrame:
    rows = []
    for file in sorted((RESULTS / suite).glob("environment__*.json")):
        rows.append({"run": file.stem.removeprefix("environment__"),
                     **json.loads(file.read_text())})
    return pd.DataFrame(rows)


def check_one_machine() -> None:
    """Stop if the times of the page would come from several machines."""
    env = environments("static")
    models = env["run"].str.partition("__ctx-")[0].str.replace("__", "/")
    env = env.loc[models.isin(REPRESENTATIVES)].reindex(columns=["run", *MACHINE_KEYS])
    machines = env.groupby(MACHINE_KEYS, dropna=False)["run"].agg(["size", "first"])
    if len(machines) > 1:
        sys.exit("The runs come from several machines, so their times cannot be "
                 "compared. Measure every model on the same one:\n"
                 + machines.to_string())


def geo_mean(x: pd.Series) -> float:
    return float(np.exp(np.log(x).mean()))


def relative(data: pd.DataFrame, cases: list[str], metric: str) -> pd.DataFrame:
    """
    Error of each model relative to the seasonal naive: one row per case, one
    column per model. A case a model did not run counts as the naive (1).
    """
    naive = data.loc[data["model"] == NAIVE].set_index("case")[metric]
    models = data.loc[data["model"] != NAIVE]
    wide = models.pivot(index="case", columns="model", values=metric)
    wide = wide.reindex(cases).div(naive.reindex(cases), axis=0)
    return wide.fillna(1.0)


def gap_to_best(rel: pd.DataFrame, best: str) -> pd.DataFrame:
    """
    Is a model worse than the best one, or is it the choice of datasets?
    Paired bootstrap over the cases of the ratio of geometric means, in %.
    """
    rng = np.random.default_rng(SEED)
    logs = np.log(rel)
    diff = logs.sub(logs[best], axis=0).to_numpy()
    idx = rng.integers(0, len(diff), size=(N_BOOT, len(diff)))
    boot = np.exp(diff[idx].mean(axis=1)) - 1
    return pd.DataFrame(
        np.percentile(boot, [2.5, 97.5], axis=0).T * 100,
        index=rel.columns, columns=["gap_low_95", "gap_high_95"],
    ).round(1)


def static_summary() -> None:
    data = load("static")
    naive = data.loc[data["model"] == NAIVE]
    target = data.loc[~data["exog"] & (data["model"] != NAIVE)]
    cases = sorted(naive["case"].unique())
    default = pd.concat([target.loc[target["context"] == "default"], naive])
    rel = relative(default, cases, "mase")
    rel_sql = relative(default, cases, "sql")
    ran = default.loc[default["model"] != NAIVE].groupby("model")["case"].nunique()
    by_model = default.loc[default["model"] != NAIVE].groupby("model")
    seconds, memory = by_model["seconds"].sum(), by_model["memory_gb"].max()

    ranks = rel.rank(axis=1, method="min")
    summary = pd.DataFrame({
        "rel_mase": rel.apply(geo_mean),
        "rel_sql": rel_sql.apply(geo_mean),
        "mean_rank": rel.rank(axis=1).mean(),
        "wins": (ranks == 1).sum(),
        "worse_than_naive": (rel > 1).sum(),
        "cases_run": ran.reindex(rel.columns).fillna(0).astype(int),
        "cases": len(cases),
        "seconds": seconds.reindex(rel.columns).round(0),
        "memory_gb": memory.reindex(rel.columns).round(1),
    }).sort_values("rel_mase")
    best = summary.index[0]
    summary = summary.join(gap_to_best(rel, best))
    # Not told apart from the best one: the interval of the gap includes zero
    summary["tied_with_best"] = summary["gap_low_95"] <= 0

    # Same context for every model
    common = pd.concat([target.loc[target["context"] == COMMON_CONTEXT], naive])
    if (common["model"] != NAIVE).any():
        rel_common = relative(common, cases, "mase")
        summary["rel_mase_common_context"] = rel_common.apply(geo_mean)

    env = environments("static")
    env = env.loc[env["run"].str.endswith("__ctx-default")]
    env["model"] = env["run"].str.removesuffix("__ctx-default").str.replace("__", "/")
    keep = ["adapter", "context_length", "device", "weights_revision",
            "weights_last_modified", "date"]
    summary = summary.join(env.set_index("model")[keep])
    parameters = pd.read_csv(RESULTS / "parameters.csv", index_col="model")
    summary = summary.join(parameters["parameters"])
    summary.index.name = "model"

    print(f"\n=== Static suite, target only, default context: {len(cases)} cases")
    print(summary.drop(columns=["weights_revision", "date"]).round(3).to_string())
    summary.round(4).to_csv(RESULTS / "summary_static.csv")
    rel.round(4).to_csv(RESULTS / "summary_static_cases.csv")

    # How often does the order of one case match the order over all the cases?
    overall = summary["rel_mase"].rank()
    spearman = rel.rank(axis=1).apply(
        lambda r: r.corr(overall[r.index], method="spearman"), axis=1
    )
    stability = pd.DataFrame([{
        "cases": len(cases), "models": rel.shape[1],
        "cases_won_by_best_overall": int((rel.idxmin(axis=1) == best).sum()),
        "models_that_win_a_case": int(((ranks == 1).sum() > 0).sum()),
        "spearman_median": round(spearman.median(), 2),
        "spearman_negative_share": round((spearman < 0).mean(), 2),
    }])
    stability.to_csv(RESULTS / "summary_static_stability.csv", index=False)
    print("\nOrder of one case against the order over all the cases:")
    print(stability.to_string(index=False))

    exog_summary(data, naive)
    classical_summary(rel, data, naive)

    skips = skipped("static")
    skips.to_csv(RESULTS / "summary_static_skipped.csv", index=False)
    if not skips.empty:
        print("\n=== Cases not run")
        print(skips.to_string(index=False))


def exog_summary(data: pd.DataFrame, naive: pd.DataFrame) -> None:
    """
    Change of the error when the variables known in advance are passed. As in
    the main table, a case a model did not run counts as the naive (1); the
    change is that of the cases it ran with and without the variables.
    """
    default = data.loc[(data["context"] == "default") & (data["model"] != NAIVE)]
    with_exog, plain = default.loc[default["exog"]], default.loc[~default["exog"]]
    if with_exog.empty:
        return
    cases = sorted(with_exog["case"].unique())
    models = sorted(with_exog["model"].unique())
    scale = naive.set_index("case")["mase"].reindex(cases)

    def rel(runs: pd.DataFrame) -> pd.DataFrame:
        wide = runs.pivot(index="case", columns="model", values="mase")
        return wide.reindex(index=cases, columns=models).div(scale, axis=0)

    rel_exog, rel_plain = rel(with_exog), rel(plain)
    change = rel_exog / rel_plain - 1
    per_model = pd.DataFrame({
        "cases_run": change.notna().sum(),
        "cases": len(cases),
        "rel_mase_exog": rel_exog.fillna(1.0).apply(geo_mean),
        "rel_mase_plain": rel_plain.fillna(1.0).apply(geo_mean),
        "better": (change < 0).sum(),
        "change_min": change.min(), "change_median": change.median(),
        "change_max": change.max(),
    }).sort_values("rel_mase_exog")
    per_model.index.name = "model"
    print("\n=== Variables known in advance: relative MASE with and without them")
    print(per_model.round(3).to_string())
    per_model.round(4).to_csv(RESULTS / "summary_static_exog.csv")
    change.round(4).to_csv(RESULTS / "summary_static_exog_cases.csv")


def classical_summary(rel: pd.DataFrame, data: pd.DataFrame, naive: pd.DataFrame) -> None:
    """
    Models of the forecaster finder study on the same cases, folds and metric,
    with all the history. In that study every model uses the variables known
    in advance of the cases that have them, so here the foundation models also
    do: their run with `--exog` in those cases, the target only in the rest.
    """
    finder = pd.read_csv(FINDER)
    finder = finder.sort_values("history_obs").groupby("case").tail(1).set_index("case")
    finder = finder.loc[finder.index.isin(rel.index)]
    default = data.loc[(data["context"] == "default") & (data["model"] != NAIVE)]
    scale = naive.set_index("case")["mase"]
    exog_runs = default.loc[default["exog"]].pivot(index="case", columns="model", values="mase")
    exog_runs = exog_runs.div(scale.reindex(exog_runs.index), axis=0)
    foundation = rel.loc[finder.index].copy()
    for case in finder.index[finder["exog_kind"].notna()]:
        if case in exog_runs.index:
            # A model without covariates keeps its forecast with the target only
            foundation.loc[case] = exog_runs.loc[case].combine_first(foundation.loc[case])
    table = pd.DataFrame({
        "exog": finder["exog_kind"].notna(),
        "best_foundation": foundation.min(axis=1),
        "best_foundation_model": foundation.idxmin(axis=1),
        "median_foundation": foundation.median(axis=1),
    })
    for column, name in CLASSICAL.items():
        table[name] = finder[column]
    print(f"\n=== Classical models of the forecaster finder study: {len(table)} cases")
    print(table.round(3).to_string())
    table.round(4).to_csv(RESULTS / "summary_static_classical.csv")
    foundation.round(4).to_csv(RESULTS / "summary_static_classical_foundation.csv")

    # The foundation models with the variables known in advance, against the
    # seasonal naive and against LightGBM (which uses them too), for the views
    # of the page. The gap between two models does not depend on the baseline.
    plain = default.loc[~default["exog"]].pivot(index="case", columns="model")
    with_exog = default.loc[default["exog"]].pivot(index="case", columns="model")
    exog_cases = finder.index[finder["exog_kind"].notna()]
    used = plain[["mase", "seconds"]].reindex(finder.index)
    used.loc[exog_cases] = with_exog[["mase", "seconds"]].reindex(exog_cases).combine_first(
        used.loc[exog_cases]
    )
    view = pd.DataFrame({
        "rel_mase": foundation.apply(geo_mean),
        "rel_lightgbm": foundation.apply(geo_mean) / geo_mean(finder["lgbm"]),
        "cases_run": used["mase"].notna().sum(),
        "cases": len(finder),
        "seconds": used["seconds"].sum().round(0),
    }).sort_values("rel_mase")
    view = view.join(gap_to_best(foundation, view.index[0]))
    view["tied_with_best"] = view["gap_low_95"] <= 0
    view.index.name = "model"
    print("\n=== With the variables known in advance where the case has them")
    print(view.round(3).to_string())
    view.round(4).to_csv(RESULTS / "summary_static_with_exog.csv")


def fresh_summary() -> None:
    detail = load("fresh", detail=True)
    naive = detail.loc[detail["model"] == NAIVE]
    key = ["case", "window", "level"]
    detail = detail.merge(naive[key + ["mase"]], on=key, suffixes=("", "_naive"))
    detail = detail.loc[detail["model"] != NAIVE]
    models = list(detail["model"].unique())
    if not models:
        return

    def rel(frame: pd.DataFrame) -> pd.Series:
        grouped = frame.groupby(["model", "window"])
        return grouped["mase"].mean() / grouped["mase_naive"].mean()

    rows = []
    for case, frame in detail.groupby("case"):
        table = rel(frame).unstack("window").reindex(columns=["pre", "post"])
        table["change"] = table["post"] / table["pre"] - 1
        table.insert(0, "case", case)
        rows.append(table)
    per_case = pd.concat(rows).reset_index()
    per_case.round(4).to_csv(RESULTS / "summary_fresh_cases.csv", index=False)
    # As in the static suite, a window a model did not run counts as the naive (1)
    cases = sorted(naive["case"].unique())
    every = pd.MultiIndex.from_product([models, cases], names=["model", "case"])
    windows = per_case.set_index(["model", "case"])[["pre", "post"]].reindex(every)
    ran = windows.notna().all(axis=1).groupby("model").sum()
    per_window = windows.fillna(1.0).groupby("model").agg(geo_mean)

    env = environments("fresh")
    env["model"] = env["run"].str.removesuffix("__ctx-default").str.replace("__", "/")
    dates = env.set_index("model")["weights_last_modified"]

    # Difference in differences against the model pretrained on synthetic data
    # only. Positive: the model loses more skill than the reference when moving
    # from the 2022 window to the 2026 one, which is what leakage would cause.
    # The interval resamples the series of each group. Only the groups with
    # several series: with one series (the demand of Spain) there is nothing to
    # resample and one series would weigh as much as 40.
    table = per_window.rename(columns={"pre": "rel_mase_2022", "post": "rel_mase_2026"})
    table["cases_run"] = ran.reindex(table.index).astype(int)
    table["cases"] = len(cases)
    table["weights_last_modified"] = dates.reindex(table.index)
    if SYNTHETIC in models:
        rng = np.random.default_rng(SEED)
        sizes = detail.groupby("case")["level"].nunique()
        several = detail.loc[detail["case"].map(sizes) >= MIN_SERIES]
        wide = several.pivot_table(
            index=["case", "level"], columns=["model", "window"], values="mase"
        )
        scale = several.pivot_table(
            index=["case", "level"], columns="window", values="mase_naive"
        )
        # Only the models that ran every series of those groups, in both windows
        complete = [
            m for m in models
            if m in wide.columns.get_level_values("model")
            and wide[m].shape[1] == 2 and not wide[m].isna().any().any()
        ]
        groups = wide.index.get_level_values("case").to_numpy()
        positions = {c: np.flatnonzero(groups == c) for c in np.unique(groups)}

        def changes(idx) -> pd.Series:
            """Change of the relative error from 2022 to 2026, mean of the logs."""
            w, s = wide.iloc[idx], scale.iloc[idx]
            cases = w.index.get_level_values("case")
            out = {}
            for model in complete:
                logs = []
                for case in np.unique(cases):
                    m = cases == case
                    pre = w.loc[m, (model, "pre")].mean() / s.loc[m, "pre"].mean()
                    post = w.loc[m, (model, "post")].mean() / s.loc[m, "post"].mean()
                    logs.append(np.log(post / pre))
                out[model] = float(np.mean(logs))
            return pd.Series(out, dtype=float)

        def did(idx) -> pd.Series:
            change = changes(idx)
            return (change - change[SYNTHETIC]).drop(SYNTHETIC)

        point = did(np.arange(len(wide)))
        boots = pd.DataFrame([
            did(np.concatenate([rng.choice(p, size=len(p)) for p in positions.values()]))
            for _ in range(2000)
        ])
        table["extra_loss"] = (np.exp(point) - 1) * 100
        table["extra_loss_low_95"] = (np.exp(boots.quantile(0.025)) - 1) * 100
        table["extra_loss_high_95"] = (np.exp(boots.quantile(0.975)) - 1) * 100
        # What the interval compares: the change of each model in those groups
        table["change"] = (np.exp(changes(np.arange(len(wide)))) - 1) * 100
        table["series"] = len(wide)
        table["groups"] = len(positions)
    table = table.sort_values("rel_mase_2026")
    print("\n=== Fresh suite: relative MASE per test window, and loss of skill from "
          f"the 2022 window to the 2026 one beyond that of {SYNTHETIC}, in % (95% "
          "bootstrap interval over the series)")
    print(table.round(3).to_string())
    table.round(4).to_csv(RESULTS / "summary_fresh.csv")
    skipped("fresh").to_csv(RESULTS / "summary_fresh_skipped.csv", index=False)


if __name__ == "__main__":
    check_one_machine()
    static_summary()
    fresh_summary()
