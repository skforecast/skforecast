# Pilot of a benchmark of the foundation models

A pilot, not a published benchmark: it was run once, on a laptop, to decide how
a benchmark page of the foundation models should be built. The analysis it
belongs to is in `dev/foundation_docs/PLAN.md` (in Spanish), section 5.

It is not part of the performance benchmarks of `benchmarks/run_benchmarks.py`.


## What it measures

- **Models**: 8 checkpoints of 6 adapters, those that install without an
  account: Chronos-2, Chronos-2 small, Chronos-2 synth (pretrained on synthetic
  data only), TimesFM 2.5, TimesFM 3.0, TiRex-2, T0 and Moirai 2.0 small.
- **Configuration**: `context_length=2048` for every model, target series only.
  A second run adds the variables known in advance in the 10 cases that have
  them.
- **Suite `static`**: the 32 distinct cases of the forecaster finder study
  (`benchmarks/forecaster_finder`), 25 public datasets of `skforecast.datasets`.
- **Suite `fresh`**: 71 public series downloaded up to 2026-11-30 without an
  account (`fresh_data.py`): page views of 40 Wikipedia articles, air
  temperature of 20 cities (daily, and hourly for 10 of them) and the
  electricity demand of Spain. Each one is evaluated on two test windows over
  the same days of the year, one in 2022 and one in 2026, after the weights of
  most of the models were published.
- **Error**: MASE, divided by the MASE of the seasonal naive of the case. Below
  1, the model beats the baseline. Geometric mean across cases.


## Results

Run on 2026-12-11 on an Apple M5 laptop with other applications open: the
times give the order of magnitude only. Versions of each run are in
`results/<suite>/environment__<model>.json`.

`static`, target only, 32 cases:

| Model | Relative MASE | Gap to the best, 95% interval | Cases won | Worse than the naive | Seconds |
|:--|--:|--:|--:|--:|--:|
| TimesFM 3.0 | 0.627 | | 5 | 1 | 113 |
| Chronos-2 synth | 0.659 | -1% to +11% | 5 | 0 | 63 |
| Chronos-2 | 0.659 | -1% to +11% | 8 | 0 | 56 |
| TimesFM 2.5 | 0.661 | -2% to +13% | 7 | 3 | 355 |
| Chronos-2 small | 0.666 | -1% to +14% | 1 | 0 | 50 |
| T0 | 0.688 | +4% to +18% | 4 | 1 | 37 |
| Moirai 2.0 small | 0.701 | +5% to +20% | 1 | 0 | 32 |
| TiRex-2 | 0.707 | +8% to +18% | 1 | 1 | 59 |

- The best model of a case is the best overall in 5 of the 32 cases. The rank
  correlation between the order of one case and the overall order has a median
  of 0.31 and is negative in 19% of the cases.
- The first five models cannot be told apart: the interval of their gap to the
  best one includes zero.
- The variables known in advance change the MASE between -34% and +23%,
  depending on the case and the model (50 pairs, lower in 74% of them).
- In the 2026 window of `fresh`, the eight models are between 0.703 and 0.739,
  in another order (rank correlation with the table above: 0.29).

Leakage, measured as the loss of skill from the 2022 window to the 2026 one
beyond that of Chronos-2 synth, which has seen no real series (70 series,
bootstrap over the series):

| Model | Last change of the weights | Extra loss | 95% interval |
|:--|:--|--:|--:|
| Chronos-2 small | 2025-12-03 | -0.2% | -2.1% to +1.8% |
| Moirai 2.0 small | 2026-01-29 | -0.1% | -2.5% to +2.2% |
| Chronos-2 | 2026-06-05 | +0.6% | -0.9% to +2.3% |
| TimesFM 2.5 | 2025-10-02 | +0.8% | -1.7% to +3.0% |
| TiRex-2 | 2026-11-13 | +1.0% | -1.0% to +2.9% |
| TimesFM 3.0 | 2026-11-27 | +1.2% | -1.3% to +3.7% |
| T0 | 2026-10-15 | +2.3% | -0.4% to +5.1% |

No interval excludes zero. In `static`, Chronos-2 synth ties with Chronos-2,
the same model pretrained on real data too.

Limits: one run, one configuration, 8 of the 14 adapters not measured, times of
a laptop in use, and a leakage test that compares two periods four years
apart. The weights of Chronos-2, TiRex-2, TimesFM 3.0 and T0 changed
after the start of the 2026 window.


## Files

| File | What it is |
|:--|:--|
| `pilot.py` | Runs one model on one suite and writes one row per case |
| `run.sh` | Calls `pilot.py` until every case is written (it stops itself above 6 GB of memory and continues in a new process) |
| `fresh_data.py` | Downloads the series of the suite `fresh` into `data/` (not committed) |
| `summarize.py` | Prints the tables above and writes `results/summary_*.csv` |
| `results/` | One CSV per model and suite, the versions of each run and the summaries |


## Reproduce

Each backend in an environment with skforecast, `psutil` and what the cases of
the forecaster finder import (`lightgbm`, `statsmodels`, `pyarrow`). On macOS,
set `SKFORECAST_DYLD_LIBRARY_PATH` as the contributor guide says.

```bash
cd benchmarks/foundation_models
python fresh_data.py                                  # a few minutes
./run.sh python naive static
./run.sh python naive fresh
./run.sh python autogluon/chronos-2-small static
./run.sh python autogluon/chronos-2-small static --exog
./run.sh python autogluon/chronos-2-small fresh
./run.sh <python of the environment of TiRex-2> NX-AI/TiRex-2 static
python summarize.py
```

`pilot.py` calls the garbage collector after every case. It creates a new
forecaster per case, and the weights of TimesFM 2.5 are not freed when the
previous one is deleted: `compile()` of `timesfm` 3.0.1 stores in the model a
function that refers to it, a cycle that only the garbage collector breaks. A
run without that call was stopped when the machine ran out of memory.
