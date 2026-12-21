---
paths:
  - "docs/**"
  - "mkdocs.yml"
  - "README.md"
---

# Documentation

## Executing notebooks

Notebooks are committed with their outputs. Re-execute them with:

```bash
python tools/docs/execute_notebooks/execute_notebooks.py [subdir_or_notebook]
```

It runs papermill and writes warning logs to `tools/docs/execute_notebooks/logs/`. Notebooks listed in `SLOW_NOTEBOOKS` inside that script are skipped unless `--include-slow` is passed or the notebook is given explicitly. Executing the whole `docs/` tree is slow, so pass the specific subdirectory or notebook that changed. It exits with 1 if a notebook fails or the run is interrupted.

`--check` executes nothing: it scans the saved outputs of every notebook in scope (excluded and slow ones included) in under a second, and exits with 1 if any has error outputs or unexecuted code cells (which would be published as missing or broken outputs), or if a `*_temp_exec.ipynb` file of a killed run is left under `docs/`.

The runner shortens the paths of the machine that ran each notebook, which would be published: the `Location` of the skforecast warning panels (`skforecast/utils/utils.py:4425`, or `notebook cell:32` for a warning that points to the code of a cell), the paths of the warnings printed to stderr and the paths in the papermill metadata. `--check` also exits with 1 if a notebook has such paths, for example one run and saved by hand in Jupyter or VS Code: fix it with `python tools/docs/execute_notebooks/local_paths.py docs/user_guides/<notebook>.ipynb` (path from the repository root), which executes nothing. An absolute path that no rule shortens (for example, a file of the standard library) is listed, the runner flags its notebook as "needs review", and it needs a new rule in `local_paths.py`.

The kernel runs from the notebook's folder, where the repo is not on the path: if the environment has a regular (non-editable) install of skforecast, the notebook silently runs that version instead of the repo code. The runner reports it in its header (`Kernel skf`, with a warning when it is not the repo code); to check it by hand, run `cd docs/user_guides && python -c "import skforecast; print(skforecast.__file__)"`. If it points to `site-packages`, run `pip install -e .` or prefix the command with `PYTHONPATH=<repo root>`.

## Page titles and descriptions

Every page has a search engine title and meta description in `tools/docs/hooks/page_meta.yml`, keyed by its path in `docs/` (notebooks cannot carry front matter). When you add, rename or remove a page, update its entry and run `python tools/docs/hooks/page_meta.py`, which checks the coverage and the rules written at the top of the YAML (title length, description of 120 to 160 characters, unique texts, no en or em dashes, no double quotes or angle brackets). CI runs it on pull requests that touch the docs.

## Page weight

Googlebot only reads the first 2 MB of the HTML of a page; the text after that point is not indexed. The hook `tools/docs/hooks/page_weight.py` writes the figures of the notebooks to files (`assets/notebook-images/` of the built site) instead of inside the HTML, and `mkdocs build` warns about every page over 1.8 MB. When a page is reported, the weight is not in its figures: look for Plotly outputs (their data goes in inline scripts), large HTML tables, or an API page with many objects. A page whose weight is accepted goes in `NOT_REPORTED` of the hook, with the reason.

## Keep user guides simple

- Write example code for the result the notebook actually produces (outputs are committed). If RFECV keeps `roll_mean_24` and `roll_mean_48`, write `RollingFeatures(stats=['mean', 'mean'], window_sizes=[24, 48])`, not a parser that handles any name.
- Avoid defensive branches, helper loops and bookkeeping (timers, counters, dicts of candidates) unless they are the point of the example.
- Say each thing once; link to the API reference or another section instead of repeating parameter descriptions. Prefer a short sentence to an admonition, and a few takeaways and links to long lists.
- Overview and introduction pages are even lighter: explain the idea at the level of the concept, name the most flexible option and link to the detailed guide. Do not add capability matrices or every exception.

## Put the answer first

Learned when the foundation model pages were rewritten (guide, catalog and benchmark):

- One page answers one question (how to use it, what exists, which one is better and at what cost). When a guide answers several, split it or link to the page that answers the others.
- The conclusion goes before the method: the main figure or table at the top, the findings by the situation of the reader ("Your data...") with a link to each section, and how it was measured after them. If the code of the figure is at the end of a notebook, that cell saves it in `docs/img/` and the first cell shows it (`<figure class="skf-figure">`, with alt text, real size and `height: auto` in its style: VS Code and other notebook viewers do not add it, and stretch the image).
- A few datasets show why a model does well or badly, they do not rank models: do not write "the best model" from them. Link to the studies with many datasets ("How we tested" in `quick-start/choose-a-forecaster.md`, `foundation-models-benchmark.md`) and put the caveat next to the claim, not at the end of the page.
- One error metric across the page; other figures (time, coverage) only where they are the point.
- Lists, counts and results copied by hand from another page or from the code go stale: link to their source or generate them.

## Foundation models before RNN

`ForecasterFoundation` carries more weight than `ForecasterRnn` wherever both appear (docs, READMEs, skills, `llms-base.txt`):

- Place Foundation before RNN in tables, section order, lists and diagrams; give it more depth and keep RNN brief. Do not propose dedicated effort for RNN unless asked.
- Present foundation models as a real forecasting option, not a mere baseline: strong zero-shot accuracy (top of GIFT-Eval and fev-bench, good with short or new series, no training), with honest costs (more compute, usually a GPU; a model trained with domain features can still win on a given dataset).
