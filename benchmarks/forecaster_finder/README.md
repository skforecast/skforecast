# Study behind the forecaster finder

The page [Which forecaster should I use?](https://skforecast.org/latest/quick-start/choose-a-forecaster.html)
and the skill `choosing-a-forecaster` tell the reader which forecasters to
compare first. This folder holds the study those rules rest on: its scripts
and the summary of its results. The page shows figures computed from
`results/rules_*.csv` and `results/extra_classification.csv`, and its build
fails if a sentence is no longer supported by them
(`tools/docs/forecaster_finder/build.py`).

It is not part of the performance benchmarks of `benchmarks/run_benchmarks.py`.


## What it measures

- 26 public datasets of `skforecast.datasets`, 35 cases: hourly, daily, weekly,
  monthly and quarterly data, one series and several, with and without
  variables known in advance.
- The same backtesting folds for every model. Every model uses all the data
  before each fold: LightGBM is refitted with an expanding window
  (`refit=True, fixed_train_size=False`), AutoARIMA and AutoETS are refitted by
  `backtesting_stats`, and the foundation model receives the history up to the
  fold.
- Error: MASE, divided by the MASE of the seasonal naive of the case. Below 1,
  the model beats the baseline.
- One configuration per model, chosen before looking at the test period.
  "LightGBM tuned" is the exception: 20 trials of `bayesian_search_forecaster`
  on a validation period taken from the training data.
- One vote per dataset in each type of data (the mean of its runs), so that a
  dataset with many variants does not count several times.

| Model in the results | What it is |
|:--|:--|
| `LightGBM snippet v2 [refit]` | The LightGBM that the scripts of the page write (`tools/docs/forecaster_finder/finder.py`) |
| `LightGBM [refit]`, `LightGBM+ [refit]` | LightGBM with the lags of the case, and a stronger one (more lags, two rolling windows, mild regularization) |
| `LightGBM tuned [refit]` | 20 trials of search on validation |
| `Foundation` | The foundation model of the page (`MODEL` in `tools/docs/forecaster_finder/finder.py`): `amazon/chronos-3-small`, on CPU |
| `AutoETS`, `AutoARIMA` | `Ets` and `Arima` with automatic selection, in the series with a season of 24 or less |
| `Seasonal naive` | `ForecasterEquivalentDate` |


## Results

`python rules.py` prints them and writes the files the page reads.

| Type of data | Datasets | Chronos-3 had the lower error | LightGBM did worse than the baseline | LightGBM tuned had a lower error than Chronos-3 |
|:--|--:|--:|--:|--:|
| One series, nothing known in advance | 16 | 15 | 7 | 1 |
| One series, variables known in advance | 7 | 7 | 1 | 0 |
| Several series | 10 | 8 | 2 | 1 |

- Chronos-3 was worse than the baseline in one dataset with several series
  (`m4_daily`), where LightGBM was 5% better than the baseline.
- The search improved LightGBM in 18 of the 33 dataset and type of data pairs
  and made it worse by more than 5% in 11.
- In the 8 monthly and quarterly datasets with one series, AutoARIMA had a
  lower error than the LightGBM of the page in 7 and than Chronos-3 in 1. One
  of the 8 has variables known in advance (`h2o_exog`): the count uses
  AutoARIMA with them (`arima_exog`), as the scripts of the page run it.
  Without them it is 6 and 1. In the four daily cases measured with and
  without them, they made AutoARIMA better in one, worse in two and left it
  the same in one.

Limits: public datasets (the foundation model may have seen some of them; the
[benchmark of foundation models](../foundation_models/README.md) also measures
recent data), one LightGBM configuration or a light automatic search, one size
of the foundation model, variables known in advance taken from observed values,
and a single dataset for classification. It does not measure a LightGBM built
with knowledge of the problem.


## Files

| File | What it is |
|:--|:--|
| `cases.py` | The 15 original cases and the helpers shared by the study (loading, folds, metric) |
| `cases_d4.py` | 20 more cases, to reach six or more datasets per type of data |
| `study.py` | The study: runs the models on the cases and writes one CSV per case |
| `rules.py` | Evidence per rule: reads `rules_runs.csv` (with `--study`, it writes it first from the CSV files of the study) and writes `rules_cells.csv`, `rules_stats.csv` and `rules_tuned.csv` |
| `results/` | Committed: the files the page reads (`rules_cells.csv`, `rules_runs.csv`, `rules_tuned.csv`, `extra_classification.csv`). Written by the study and ignored by git: one CSV per case (`d4_` for the added cases), controls (`extra_*`), per-series and per-fold errors (`detail/`) and the versions of each run (`environment*.json`) |


## Reproduce

In an environment with the versions of `requirements.txt` and the repository
installed (`pip install -e .`). Times on 4 cores without GPU. The results per
case are not committed, so `rules.py --study` needs the study to be run first
(about 2 hours and a quarter in all).

```bash
cd benchmarks/forecaster_finder
python -I study.py              # the 15 original cases (35 min)
python -I study.py --extra      # other sites and subsets, classification (15 min)
python -I study.py --horizon    # a horizon four times shorter (7 min)
python -I study.py --d4         # the 20 added cases (25 min)
python -I study.py --snippet    # the LightGBM of the page, as it is written (3 min)
python -I study.py --arima      # AutoARIMA, also with exog (2 min)
python -I study.py --tune       # LightGBM with 20 trials of search (50 min)
python -I rules.py --study      # figures of the page
python ../../tools/docs/forecaster_finder/build.py   # checks the sentences and rewrites the page
```

To change the foundation model, or its version, only its column of
`rules_runs.csv` is computed again (about 7 minutes):

```bash
python -I study.py --foundation
python -I rules.py
python ../../tools/docs/forecaster_finder/build.py
```

Run the study again in every minor version and when the version of LightGBM
changes. If a figure changes, the page
changes with it; if a rule stops holding, rewrite its sentence in
`tools/docs/forecaster_finder/finder.py`.
