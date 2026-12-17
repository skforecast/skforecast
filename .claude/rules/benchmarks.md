---
paths:
  - "benchmarks/*"
  - "benchmarks/benchmarks/**"
  - ".github/workflows/benchmarks.yml"
  - "docs/faq/skforecast-benchmark.ipynb"
---

# Benchmarks

The results of `.github/workflows/benchmarks.yml` are in `benchmarks/benchmark.csv`, one row per function and run. GitHub assigns a different CPU to each run, and the available models change over time, so raw averages of two versions are not comparable: with all the runs mixed, 0.28.0 looked 29 % slower with pandas 3 than with pandas 2, and the real figure was about 5 to 7 %.

To compare versions or environments:

- **Compare within the same `cpu_model`**, then summarise the ratios over the models that both sides share. Never fix one model for good, it will stop appearing. Rows before 0.24.0 have no `cpu_model`: do not draw precise conclusions from them.
- **The same model can run at two speeds** (seen with the AMD EPYC 9V74, about 15 % apart). `ForecasterStats_fit_auto` hardly depends on pandas, so its time tells whether two runs of the same skforecast version are comparable.
- **Use `run_time_median`**, not `run_time_avg`: a single slow call (for example, a numba compilation in the first one) inflates the average. With only 5 repetitions (`n_repeats`), as in the multiseries `fit`, check `run_time_avg` too: the median can jump between two levels of time and even change the sign of a difference.
- **Do not mix environments**: separate the rows by `pandas_version` and `pyarrow_version` (`NaN`: not recorded; `not installed`: measured without it). Up to 0.28.0 the reference is pandas 2; 0.28.0 was also measured with pandas 3, as the baseline for 0.29.0.
- **Compare only rows with the same `function_hash`**: a different one means that the code of the benchmark changed.
- **Report the number of runs per CPU.** With one or two, the direction of a difference that repeats on every CPU is credible, its exact size is not.

`summarize_version_regressions`, in `docs/faq/skforecast-benchmark.ipynb`, applies the comparison by CPU, the median and the `function_hash` check. The lines of the plots in that notebook do not.

While the workflow runs on a branch, do not push to it: each repetition commits its rows there.
