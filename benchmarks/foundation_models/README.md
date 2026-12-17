# Benchmark of the foundation models

The scripts and the results behind the page
[Benchmark of foundation models](https://skforecast.org/latest/user_guides/foundation-models-benchmark.html)
of the documentation. The page is rendered from `results/summary_*.csv` when
the docs are built (`tools/docs/hooks/foundation_benchmark.py`), so the numbers
are only written here, in the results.

It is not part of the performance benchmarks of `benchmarks/run_benchmarks.py`.


## What it measures

- **Models**: the checkpoint that represents every adapter of
  `skforecast.foundation` (`default_model_id`): the first of each environment in
  `models.tsv`, and the only ones in the summaries and in the page. The results
  also have other sizes of Chronos-3 (`tiny`, `mini` and `base`) and of Chronos-2
  (`amazon/chronos-2`), measured to choose the one to show, and
  `autogluon/chronos-2-synth`, pretrained on synthetic data only, which is the
  reference of the leakage test.
- **Configuration**: `FoundationModel(model_id)` with its default arguments, as
  a user gets it, target series only. Two more runs of the suite `static`: one
  with `context_length=2048` for every model, and one with the variables known
  in advance in the 10 cases that have them. One exception, which changes the
  time and not the forecasts: TabICL and TabPFN-TS run in one process
  (without an NVIDIA GPU their packages start up to eight, each with a copy of
  the model, more memory than the laptop has).
- **Limits**: a case that takes more than 30 minutes (`--max-seconds`) or more
  than 12 GB of memory (`--max-memory-gb`, the process and those it starts),
  or that fails, is written to `*.skipped.csv` and counts as the seasonal naive
  forecast. For the memory and the failures, only after trying it again in a
  new process.
- **Suite `static`**: 31 cases of the forecaster finder study
  (`benchmarks/forecaster_finder`), public datasets of `skforecast.datasets`.
  `h2o_monthly` is left out because it is the series of `h2o_exog_monthly`, with
  the same test window (`DUPLICATED_CASES` in `summarize.py`).
  The results of LightGBM, AutoARIMA and AutoETS on the same cases are taken
  from that study.
- **Suite `fresh`**: 71 public series downloaded up to 2026-11-30 without an
  account (`fresh_data.py`): page views of 40 Wikipedia articles, air
  temperature of 20 cities (daily, and hourly for 10 of them) and the
  electricity demand of Spain. Each one is evaluated on two test windows over
  the same days of the year, one in 2022 and one in 2026, with the same length
  of history (2048 observations plus one season).
- **Error**: MASE of the median forecast and scaled quantile loss of the
  quantiles 0.1 to 0.9, both divided by those of the seasonal naive of the
  case. Below 1, the model beats the baseline. Geometric mean across cases. A
  case a model could not run counts as the seasonal naive.
- **Time**: seconds of the whole backtest of each case, which includes loading
  the weights. Each backend chooses its device, written in
  `results/<suite>/environment__<run>.json` with the versions of the run.

The published run was made on a laptop (Apple M5, 16 GB) with other
applications open, without an NVIDIA GPU: the times give the order of
magnitude, not a comparison to the second. Run it on your machine to compare
them.

Limits: one run per model, and the adapters are not compared with a direct
call to their backends, so a result measures the model as skforecast calls it.
The leakage test compares two periods four years apart.


## Files

| File | What it is |
|:--|:--|
| `models.tsv` | Environment and `model_id` of every model |
| `envs.py` | Creates the environment of each backend with uv, in `envs/` (not committed) |
| `fresh_data.py` | Downloads the series of the suite `fresh` into `data/` (not committed) |
| `prepare_data.py` | Writes the data of every case to `data/`, so that the environments of the backends only need pandas to read it |
| `benchmark.py` | Runs one model on one suite and writes one row per case |
| `run.sh` | Calls `benchmark.py` until every case is written or skipped (it stops itself above its memory and time limits and continues in a new process) |
| `run_all.sh` | Calls `run.sh` for every model of `models.tsv` |
| `count_parameters.py` | Counts the parameters of each model in memory and writes `results/parameters.csv` |
| `outdated.py` | Lists the models whose weights or backend have changed since they were measured |
| `summarize.py` | Prints the tables and writes `results/summary_*.csv` |
| `results/` | One CSV per run, the cases it could not run (`*.skipped.csv`), the versions of each run and the summaries |


## Reproduce

`prepare_data.py` needs an environment with skforecast and what the cases of
the forecaster finder import (`lightgbm`, `statsmodels`, `pyarrow`); on macOS,
set `DYLD_LIBRARY_PATH` as the contributor guide says. The rest only needs
Python 3.11 or later and `uv`. TabPFN-TS, ChakraTS and TimeH2O need an account
(`TABPFN_TOKEN`, `YHAT_MODELS_TOKEN` and a Hugging Face login that has accepted
the conditions of `h2oai/timeh2o-v1`): without it, their cases are written to
`*.skipped.csv`.

```bash
cd benchmarks/foundation_models
python fresh_data.py                     # a few minutes
python prepare_data.py
python envs.py                           # one environment per backend, about 14 GB
python benchmark.py --model naive --suite static
python benchmark.py --model naive --suite fresh
./run_all.sh static
./run_all.sh static --context 2048
./run_all.sh static --exog
./run_all.sh fresh
python count_parameters.py
python summarize.py
```

`--context 2048` goes after the default run: it copies from it the cases whose
series fit in both contexts, where the model receives the same observations. In
the suite `fresh`, a model stops at the first group it cannot run, because the
leakage test only compares the models that run every series.

One model only:

```bash
./run.sh envs/tirex2/bin/python NX-AI/TiRex-2 static
```


## When to run it again

The whole benchmark took more than a day, and four models (Nori, ci-proto,
TabPFN-TS and TabICL) took 92% of that time. The results of each model are in
their own files, so run only what has changed:

| What has changed | What to run |
|:--|:--|
| A new version of skforecast, with the same adapters and backends | Nothing |
| A new model | Add it to `models.tsv`, create its environment, and run the four passes with it (`run.sh`: `static`, `static --context 2048`, `static --exog`, `fresh`) |
| New weights or a new version of the backend (`outdated.py` lists them), or a change in the forecasts of the adapter | Delete the results of that model, and its environment if the backend is new (`envs.py` does not update the ones that exist), and run its four passes |
| The cases or the metrics | Everything |
| The machine | Everything, starting from an empty `results/` (see below) |

To delete the results of a model, for example TiRex-2:

```bash
find results \( -name "NX-AI__TiRex-2__*" -o -name "environment__NX-AI__TiRex-2__*" \) -delete
```

Then run `count_parameters.py` (it only counts the models that are not in
`results/parameters.csv`: delete the row of a model with new weights) and
`summarize.py`, and read the page: its texts take the numbers from the results,
but the order of the catalog and the guides do not.

**Weights newer than the data.** The leakage test compares 2022 with 2026. For a
model trained after October 2026, the 2026 windows may not be unseen: move them
and the end of the download (`GROUPS`, `DAILY_WINDOWS` and `END` in
`fresh_data.py`), which means running the suite `fresh` again with every model.

**On another machine.** The errors barely depend on it, but the times do, so the
page cannot mix two: `summarize.py` stops if it finds them. Besides running
everything:

- Update `MACHINE` in `tools/docs/hooks/foundation_benchmark.py` and the text of
  `docs/user_guides/foundation-models-benchmark.md` that names the laptop.
- Review the limits, chosen for a laptop with 16 GB (`--max-memory-gb` and
  `--max-seconds` of `benchmark.py`). With more memory or an NVIDIA GPU, the
  models that left cases out may run all of them.
- The memory column is that of the process. On macOS it includes the memory of
  the GPU; with an NVIDIA GPU it does not.
- The scripts need a Unix shell: on Windows, use WSL.

`benchmark.py` calls the garbage collector after every case. It creates a new
forecaster per case, and the weights of TimesFM 2.5 are not freed when the
previous one is deleted: `compile()` of `timesfm` 3.0.1 stores in the model a
function that refers to it, a cycle that only the garbage collector breaks.
