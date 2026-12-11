"""
Tables of the pilot, from the files written by `pilot.py`.

Usage:
    python summarize.py            # prints the tables and writes results/summary_*.csv
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parent / "results"
NAMES = {
    "naive": "Seasonal naive",
    "autogluon/chronos-2-small": "Chronos-2 small",
    "amazon/chronos-2": "Chronos-2",
    "autogluon/chronos-2-synth": "Chronos-2 synth",
    "google/timesfm-2.5-200m-pytorch": "TimesFM 2.5",
    "google/timesfm-3.0-pytorch": "TimesFM 3.0",
    "soda-inria/tabicl": "TabICL",
    "NX-AI/TiRex-2": "TiRex-2",
    "theforecastingcompany/t0-alpha": "T0",
    "Salesforce/moirai-2.0-R-small": "Moirai 2.0 small",
    "Synthefy/Nori": "Nori",
}
# Reference without real data in its pretraining: it cannot have seen any series
SYNTHETIC = "Chronos-2 synth"
# Last change of the weights repository on the Hugging Face Hub, read on
# 2026-12-11 (`HfApi().model_info(repo).last_modified`). The 2026 test windows
# start on 2026-06-01 (daily) and 2026-10-01 (hourly): a model whose date is
# later may have seen part of them.
WEIGHTS_DATE = {
    "Chronos-2 small": "2025-12-03", "Chronos-2": "2026-06-05",
    "Chronos-2 synth": "2025-12-03", "TimesFM 2.5": "2025-10-02",
    "TimesFM 3.0": "2026-11-27", "TiRex-2": "2026-11-13", "T0": "2026-10-15",
    "Moirai 2.0 small": "2026-01-29", "TabICL": "2026-02-18", "Nori": "2026-08-24",
}


def load(suite: str, detail: bool = False) -> pd.DataFrame:
    folder = RESULTS / suite / ("detail" if detail else "")
    frames = [
        pd.read_csv(f, dtype={"window": "string"}) for f in sorted(folder.glob("*.csv"))
    ]
    data = pd.concat(frames, ignore_index=True)
    data["window"] = data["window"].fillna("").astype(str)
    data["model"] = data["model"].map(NAMES)
    return data


def geo_mean(x: pd.Series) -> float:
    return float(np.exp(np.log(x).mean()))


def static_summary() -> None:
    data = load("static")
    naive = data.loc[data["model"] == "Seasonal naive"].set_index("case")["mase"]
    data["rel"] = data["mase"] / data["case"].map(naive)

    plain = data.loc[~data["exog"]]
    rel = plain.pivot(index="case", columns="model", values="rel").dropna()
    models = [m for m in rel.columns if m != "Seasonal naive"]
    ranks = rel[models].rank(axis=1)
    seconds = plain.pivot(index="case", columns="model", values="seconds").loc[rel.index]
    summary = pd.DataFrame({
        "rel_mase_geo_mean": rel[models].apply(geo_mean),
        "mean_rank": ranks.mean(),
        "wins": (ranks == 1).sum(),
        "worse_than_naive": (rel[models] > 1).sum(),
        "seconds_total": seconds[models].sum(),
    }).sort_values("rel_mase_geo_mean")
    # Is a model worse than the best one, or is it the choice of datasets?
    # Paired bootstrap over the cases of the ratio of geometric means.
    rng = np.random.default_rng(123)
    logs = np.log(rel[models])
    diff = logs.sub(logs[summary.index[0]], axis=0).to_numpy()
    idx = rng.integers(0, len(diff), size=(5000, len(diff)))
    boot = np.exp(diff[idx].mean(axis=1)) - 1
    gap = pd.DataFrame(
        np.percentile(boot, [2.5, 97.5], axis=0).T * 100,
        index=logs.columns, columns=["vs_best_low_95", "vs_best_high_95"],
    )
    summary = summary.join(gap.round(1))
    print(f"\n=== Static suite, target only: {len(rel)} cases")
    print(summary.round(3).to_string())
    summary.to_csv(RESULTS / "summary_static.csv")
    rel.round(3).to_csv(RESULTS / "summary_static_cases.csv")

    # How often does the order of one case match the order over all the cases?
    overall = summary["rel_mase_geo_mean"].rank()
    same_winner = (ranks.idxmin(axis=1) == overall.idxmin()).mean()
    spearman = ranks.apply(lambda r: r.corr(overall[r.index], method="spearman"), axis=1)
    print(f"\nCases whose best model is the best overall: {same_winner:.0%}")
    print("Spearman correlation between the order of one case and the overall "
          f"order: median {spearman.median():.2f}, below 0.5 in "
          f"{(spearman < 0.5).mean():.0%} of the cases, negative in "
          f"{(spearman < 0).mean():.0%}")
    print("\nSpread of the relative MASE across cases (min, median, max):")
    print(rel[models].agg(["min", "median", "max"]).T.round(2).to_string())

    with_exog = data.loc[data["exog"]]
    if not with_exog.empty:
        both = with_exog.merge(
            plain, on=["case", "model"], suffixes=("_exog", "_plain")
        )
        both["change"] = both["mase_exog"] / both["mase_plain"] - 1
        table = both.pivot(index="case", columns="model", values="change")
        print("\n=== Change of the MASE when the variables known in advance are used")
        print((table * 100).round(1).to_string())
        table.to_csv(RESULTS / "summary_static_exog.csv")


def fresh_summary(n_boot: int = 2000, seed: int = 123) -> None:
    detail = load("fresh", detail=True)
    naive = detail.loc[detail["model"] == "Seasonal naive"]
    key = ["case", "window", "level"]
    detail = detail.merge(naive[key + ["mase"]], on=key, suffixes=("", "_naive"))
    models = [m for m in detail["model"].unique() if m != "Seasonal naive"]

    def rel(frame: pd.DataFrame) -> pd.Series:
        grouped = frame.groupby(["model", "window"])
        return grouped["mase"].mean() / grouped["mase_naive"].mean()

    print("\n=== Fresh suite: MASE relative to the seasonal naive, per test window")
    rows = []
    for case, frame in detail.groupby("case"):
        table = rel(frame).unstack("window")[["pre", "post"]]
        table["change"] = table["post"] / table["pre"] - 1
        table.insert(0, "case", case)
        rows.append(table.loc[models])
    per_case = pd.concat(rows).reset_index()
    per_case["weights_date"] = per_case["model"].map(WEIGHTS_DATE)
    print(per_case.round(3).to_string(index=False))
    per_case.to_csv(RESULTS / "summary_fresh_cases.csv", index=False)

    # Difference in differences against the model pretrained on synthetic data
    # only. Positive: the model loses more skill than the reference when moving
    # from the 2022 window to the 2026 one, which is what leakage would cause.
    # The interval resamples the series of each case.
    if SYNTHETIC not in models:
        return
    # Only the groups with several series: with one series (the demand of
    # Spain) there is nothing to resample and one series would weigh as much
    # as 40.
    rng = np.random.default_rng(seed)
    sizes = detail.groupby("case")["level"].nunique()
    several = detail.loc[detail["case"].map(sizes) >= 5]
    wide = several.pivot_table(
        index=["case", "level"], columns=["model", "window"], values="mase"
    )
    scale = several.pivot_table(
        index=["case", "level"], columns="window", values="mase_naive"
    )

    def did(idx) -> pd.Series:
        out = {}
        w, s = wide.iloc[idx], scale.iloc[idx]
        cases = w.index.get_level_values("case")
        for model in models:
            if model == SYNTHETIC:
                continue
            logs = []
            for case in cases.unique():
                m = cases == case
                skill = {
                    (name, win): w.loc[m, (name, win)].mean() / s.loc[m, win].mean()
                    for name in (model, SYNTHETIC) for win in ("pre", "post")
                }
                logs.append(
                    np.log(skill[(model, "post")] / skill[(model, "pre")])
                    - np.log(skill[(SYNTHETIC, "post")] / skill[(SYNTHETIC, "pre")])
                )
            out[model] = float(np.mean(logs))
        return pd.Series(out)

    point = did(np.arange(len(wide)))
    cases = wide.index.get_level_values("case").to_numpy()
    positions = {c: np.flatnonzero(cases == c) for c in np.unique(cases)}
    boots = pd.DataFrame([
        did(np.concatenate([rng.choice(p, size=len(p)) for p in positions.values()]))
        for _ in range(n_boot)
    ])
    table = pd.DataFrame({
        "extra_loss_vs_synth": np.exp(point) - 1,
        "low_95": np.exp(boots.quantile(0.025)) - 1,
        "high_95": np.exp(boots.quantile(0.975)) - 1,
    })
    table.insert(0, "weights_date", table.index.map(WEIGHTS_DATE))
    table = table.sort_values("extra_loss_vs_synth")
    print("\n=== Loss of skill from the 2022 window to the 2026 window, beyond "
          f"that of {SYNTHETIC} (mean over the {len(positions)} groups with several "
          f"series, {len(wide)} series, 95% bootstrap interval, in %)")
    numbers = ["extra_loss_vs_synth", "low_95", "high_95"]
    table[numbers] = (table[numbers] * 100).round(1)
    print(table.to_string())
    table.to_csv(RESULTS / "summary_fresh_leakage.csv")


if __name__ == "__main__":
    static_summary()
    fresh_summary()
