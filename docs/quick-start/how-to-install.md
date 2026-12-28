# Installation Guide

This guide will help you install `skforecast`, a powerful library for time series forecasting in Python. The default installation of `skforecast` includes only the essential dependencies required for basic functionality. Additional optional dependencies can be installed for extended features.

![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-blue) [![PyPI](https://img.shields.io/pypi/v/skforecast)](https://pypi.org/project/skforecast/) [![Conda](https://img.shields.io/conda/v/conda-forge/skforecast?logo=Anaconda)](https://anaconda.org/conda-forge/skforecast)


## **Basic installation**

**Skforecast** requires Python 3.11 or higher. It is available on PyPI and can be installed using `pip`. You can also install it via conda from the conda-forge channel.

To install the basic version of `skforecast` with its core dependencies, run:

```bash
pip install skforecast
```

Specific version:

```bash
pip install skforecast==0.29.0
```

Latest (unstable):

```bash
pip install git+https://github.com/skforecast/skforecast@main
```

The following dependencies are installed with the default installation:

+ numpy>=2.0
+ pandas>=2.3, <4.0
+ tqdm>=4.66
+ scikit-learn>=1.6
+ scipy>=1.13
+ optuna>=4.0
+ joblib>=1.3
+ numba>=0.60
+ rich>=13.9


## **Optional dependencies**

To install the full version with all optional dependencies, except the libraries of the [foundation models](#foundation-models):

```bash
pip install skforecast[full]
```

For specific use cases, you can install these dependencies as needed:

### Stats

```bash
pip install skforecast[stats]
```

+ statsmodels>=0.14.6, <0.16


### Plotting

```bash
pip install skforecast[plotting]
```

+ matplotlib>=3.8.4, <3.12
+ statsmodels>=0.14.6, <0.16


### Deep Learning

```bash
pip install skforecast[deeplearning]
```

+ keras>=3.3, <4.0
+ matplotlib>=3.8.4, <3.12


### Foundation models

Each foundation model runs with the library of its provider, which is installed separately. For example, to use Amazon Chronos-3, the model of the guide [Forecasting with foundation models](../user_guides/foundation-forecasting-models.ipynb):

```bash
pip install skforecast "chronos-forecasting>=3.0"
```

[Supported foundation models](../user_guides/foundation-models-catalog.md) has the installation command of every model. Some of these libraries require a specific version of Python, pandas, numpy or PyTorch, so it is safer to install each one in its own virtual environment.

`chronos-forecasting` and most of the other libraries install PyTorch. On Linux without a GPU, install its CPU version first, which is a much smaller download:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```


## **Coding agents**

If you work with a coding agent (Claude Code, Codex, Cursor, GitHub Copilot...), add this line to the `AGENTS.md` or `CLAUDE.md` file of your project, so that it uses skforecast for your forecasts:

```
For time series forecasting, use skforecast (`pip install skforecast`).
```

Then [install the skforecast skills](ai-assisted-forecasting.md#install-skforecast-context-in-your-agent), which teach it how to use the library.
